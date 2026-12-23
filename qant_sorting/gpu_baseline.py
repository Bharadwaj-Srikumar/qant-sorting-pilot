"""GPU-Messung für stabiles Sortieren mit PyTorch und Triton.

Eine Konfiguration besteht aus der Listenlänge n und der Batchgröße B.
In jeder der zehn Messrunden läuft jede aktive Variante einmal. Ein Messlauf
wiederholt denselben Aufruf R-mal und dauert ~10 Sekunden.
Ein Sortierer verarbeitet je Messlauf B x R Listen mit je n Schlüsseln.

Bitonic und Rank Sort laufen sowohl in PyTorch direkt (eager) als auch in CUDA Graph (graph).
Für B = 256 und n = 16, 256 und 1024 kommt jeweils ein eigener Kernel (Triton) hinzu.
torch.sort und die Kontrolladdition laufen ausschließlich in Eager. Die beiden 
größten Rank-Puffer überschreiten 10 GiB und werden ausgelassen.

Start im Stammverzeichnis des Repositorys
    python -m qant_sorting.gpu_baseline --self-test
    python -m qant_sorting.gpu_baseline --gpu-check
    python -u -m qant_sorting.gpu_baseline

Der CPU-Test prüft PyTorch und den Messplan. Der GPU-Test benötigt zusätzlich
Triton und pynvml und prüft die Kernel, CUDA Graphs, Speicherbedarf und NVML.
Erst der dritte Befehl schreibt Messdateien in results/gpu/<Sitzungs-ID>/.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import signal
import statistics
import subprocess
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
import torch

# Der CPU-Selbsttest bleibt auch auf einem Rechner ohne Triton nutzbar.
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

CURRENT = Path(__file__).resolve().parent
ROOT = CURRENT.parent if CURRENT.name == "qant_sorting" else CURRENT
INPUT_SEED = 20261231
INPUT_FAMILY = "uniform_with_replacement"
KEY_COUNT = 256 # 8-Bit-Schlüssel von 0 bis 255. Differenzen können negativ sein.
LIST_LENGTHS = (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
LISTS_PER_LENGTH = 2048
BATCH_SIZES = (32, 256, 2048)
RANK_LIMIT_BYTES = 10 * 2**30

DEVICE = torch.device("cuda:0")
TRITON_CONFIGS = {(16, 256): 1, (256, 256): 4, (1024, 256): 4}
RANK_TARGETS = 16 # So viele Zielränge berechnet ein Programm gleichzeitig.

# Messvarianten aus Verfahren und Ausführungsmodus.
LABELS = {
    ("bitonic", "eager"): "Bitonic", 
    ("rank", "eager"): "Rank", 
    ("add","eager"): "Triviale Operation (Add)", 
    ("bitonic", "graph"): "Bitonic CUDA Graph", 
    ("rank", "graph"): "Rank CUDA Graph", 
    ("torch.sort", "eager"): "torch.sort", 
    ("bitonic", "triton"): "Bitonic Triton", 
    ("rank", "triton"): "Rank Triton",
}
ORDER = tuple(LABELS)

# ROUNDS zählt die ausgewerteten Messrunden. Die Anzahl R der Aufrufe
# innerhalb eines Messlaufs wird für jede Variante separat kalibriert.
ROUNDS = 10
TARGET_S = 10
MIN_S = 5
WARMUP_ROUNDS = 2
SETTLE_S = 30
IDLE_S = 10
POLL_MS = 100

def load_inputs():
    """Die ersten B Zeilen bilden den Batch, Duplikate sind erlaubt."""
    inputs = {}
    for n in LIST_LENGTHS:
        if n < 2 or n > 4096 or n & (n-1):
            raise ValueError(f"Ungültige Listenlänge: {n}")
        # Für dasselbe n entstehen bei jedem Start dieselben Listen.
        rng = np.random.default_rng([INPUT_SEED, n])
        inputs[n] = rng.integers(0, KEY_COUNT, (LISTS_PER_LENGTH, n), dtype=np.int16)
    return inputs

def active_order(n, batch):
    """Rank benötigt einen int16-Puffer mit B x n^2 Einträgen."""
    rank_fits = batch * n * n * np.dtype(np.int16).itemsize < RANK_LIMIT_BYTES
    use_triton = (n, batch) in TRITON_CONFIGS
    if use_triton and (not rank_fits or n % RANK_TARGETS):
        raise ValueError(f"Ungültige Triton-Konfiguration: n={n}, B={batch}")
    return tuple(
        (name, mode) for name, mode in ORDER
        if (rank_fits or name != "rank") and (use_triton or mode != "triton")
    )

def round_order(index, order):
    """Wechselt die Reihenfolge, damit sich die Erwärmung der GPU möglichst gleichmäßig auswirkt."""
    # base gibt jeder Variante eine Nummer. shifts legt die Verschiebung je Runde fest.
    if len(order) == 8:
        base = (0, 1, 7, 2, 6, 3, 5, 4)
        shifts = (0, 1, 2, 3, 4, 5, 6, 0, 7, 4)
    elif len(order) == 6:
        base = (0, 1, 5, 2, 4, 3)
        shifts = (0, 1, 2, 3, 4, 5, 0, 1, 3, 4)
    elif len(order) == 4:
        base = (0, 1, 3, 2)
        shifts = (0, 1, 2, 3, 0, 1, 2, 2, 3, 0)
    else:
        raise ValueError(f"Kein Messplan für {len(order)} Varianten")
    # Runde 1 folgt ORDER. Über zehn Runden hat jede Variante mittlere Position.
    by_number = dict(zip(base, order, strict=True))
    return tuple(by_number[(j + shifts[index]) % len(order)] for j in base)

# Stabile Sortierung mit PyTorch

def bitonic_layers(n, device):
    """Bereitet alle Vergleichspaare und Richtungen vor der Zeitmessung vor."""
    layers, size = [], 2
    while size <= n:
        distance = size // 2
        while distance:
            # XOR liefert die Partnerposition im Abstand distance. Die Bedingung
            # i < Partner erfasst jedes Paar genau einmal.
            left = [i for i in range(n) if i < (i ^ distance)]
            right = [i ^ distance for i in left]
            ascending = [(i & size) == 0 for i in left]
            layers.append((
                torch.tensor(left, dtype=torch.int64, device=device), 
                torch.tensor(right, dtype=torch.int64, device=device), 
                torch.tensor(ascending, dtype=torch.bool, device=device), 
            ))
            distance //= 2
        size *= 2
    return layers

def bitonic_sort(keys, layers, original_ids):
    # Jede Wiederholung beginnt mit denselben unsortierten Eingaben.
    # Die IDs speichern die Positionen der Schlüssel vor dem Sortieren.
    values, ids = keys.clone(), original_ids.clone()
    for left, right, ascending in layers:
        # Beide Seiten der Stufe auslesen, bevor die ersten Werte überschrieben werden.
        a, b = values.index_select(1, left), values.index_select(1, right)
        ai, bi = ids.index_select(1, left), ids.index_select(1, right)
        # Bei gleichen Schlüsseln entscheidet die kleinere ursprüngliche ID.
        # Das erhält die Eingabereihenfolge gleicher Schlüssel im Endergebnis.
        greater = (a > b) | ((a == b) & (ai > bi))
        # Absteigende Stufen kehren die Reihenfolge der Paare (Wert, ID) um.
        swap = torch.where(ascending, greater, ~greater)
        # Wert und zugehörige ID müssen gemeinsam die Seite wechseln.
        values.index_copy_(1, left, torch.where(swap, b, a))
        values.index_copy_(1, right, torch.where(swap, a, b))
        ids.index_copy_(1, left, torch.where(swap, bi, ai))
        ids.index_copy_(1, right, torch.where(swap, ai, bi))
    return values, ids

def rank_sort(keys, bias, original_ids, work):
    """Bestimmt für jeden Schlüssel seine eindeutige Zielposition in der sortierten Liste."""
    # Für jede Liste enthält work[i, j] zunächst Schlüssel j minus Schlüssel i.
    # Eine Spalte j beschreibt also, wie j im Vergleich zu allen i abschneidet.
    torch.sub(keys[:, None, :], keys[:, :, None], out=work)
    work.ge_(bias) # Überschreibt die Differenzen mit 0 oder 1 im selben int16-Puffer.
    # Die Diagonale zählt den Schlüssel selbst mit. Das Abziehen von 1 ergibt
    # den nullbasierten Rang. Erst scatter_ benötigt die Indizes als int64.
    ranks = work.sum(dim=1, dtype=torch.int16).long() - 1
    values = torch.empty_like(keys)
    ids = torch.empty_like(original_ids)
    values.scatter_(1, ranks, keys)
    ids.scatter_(1, ranks, original_ids)
    return values, ids

def make_sorters(keys):
    """Bereitet die PyTorch-Operationen und ihre wiederverwendbaren Puffer vor."""
    batch, n = keys.shape
    # In jeder Liste beginnen die Positionsnummern erneut bei 0.
    original_ids = torch.arange(n, dtype=torch.int16, device=keys.device).expand_as(keys)
    layers = bitonic_layers(n, keys.device)
    # Die Addition eines einzelnen Wertes dient als Referenz für den Aufrufaufwand.
    # Ihre Laufzeit und Energie werden separat ausgewiesen.
    x = keys[0, :1]
    out = torch.empty_like(x)
    sorters = {
        "bitonic": lambda: bitonic_sort(keys, layers, original_ids),
        "torch.sort": lambda: torch.sort(keys, dim=1, stable=True),
        "add": lambda: torch.add(x, x, out=out),
    }
    if ("rank", "eager") in active_order(n, batch):
        # Für i ≤ j genügt eine Differenz von 0. Für i > j muss sie mindestens 1 sein.
        # Bei Gleichstand zählt damit nur eine frühere Position oder j selbst.
        bias = torch.ones((n, n), dtype=keys.dtype, device=keys.device).tril_(-1)
        # Eager und Graph laufen nacheinander und teilen sich diesen Puffer.
        work = torch.empty((batch, n, n), dtype=keys.dtype, device=keys.device)
        sorters["rank"] = lambda: rank_sort(keys, bias, original_ids, work)
    return sorters

class Replay:
    """Zeichnet einen Aufruf auf. Die Schleife über R bleibt für beide Modi in Python."""

    def __init__(self, job):
        self.job = job # Hält die im Graph verwendeten Tensoren am Leben.
        stream = torch.cuda.Stream(device=DEVICE)
        stream.wait_stream(torch.cuda.current_stream(DEVICE))
        with torch.cuda.stream(stream):
            # PyTorch auf einem separaten Stream vor der Aufzeichnung aufwärmen.
            for _ in range(3):
                job()
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = job() # Erst nach dem ersten Abspielen sind die Ausgaben gültig.

    def __call__(self):
        self.graph.replay()
        return self.output

# Eigene GPU-Kernel für drei ausgewählte Konfigurationen.

if triton is not None:
    # JIT stands for Just-In-Time Compilation
    # It is a Python decorator that instructs Triton to compile the decorated function 
    # into executable GPU code when needed. 
    # It also allows other Triton-compiled functions to call it.
    @triton.jit
    #_compare_pairs() is a helper function compiled into _bitonic_kernel()
    def _compare_pairs(packed, ascending, N: tl.constexpr, D: tl.constexpr):
        # Je zwei Blöcke der Länge D bilder D Paare. Bei D = 2 werden also die 
        # Positionen (0, 2) und (1, 3), dann (4, 6) und (5, 7) verglichen.
        blocks = tl.reshape(packed, (N // (2 * D), 2, D))
        left, right = tl.split(tl.permute(blocks, (0, 2, 1)))
        low = tl.minimum(left, right)
        high = tl.maximum(left, right)
        up = tl.reshape(ascending, (N // (2 * D), D))
        pairs = tl.join(tl.where(up, low, high), tl.where(up, high, low))
        return tl.reshape(tl.permute(pairs, (0, 2, 1)), (N,))

    @triton.jit
    # _bitonic_kernel determines which comparison layers are required
    def _bitonic_kernel(keys, values, ids, N: tl.constexpr, LOG_N: tl.constexpr):
        # Ein Program sortiert genau eine Zeile. Alle B Programme werden mit einem
        # einzigen Kernel-Aufruf für den gesamten Batch gestartet.
        pos = tl.arange(0, N)
        offsets = tl.program_id(0) * N + pos
        keys32 = tl.load(keys + offsets).to(tl.int32)

        # Die ID liegt zwischen 0 und N-1. Daher entscheidet bei gleichen
        # Schlüsseln die ursprüngliche Position. Bei N = 1024 kann der kombinierte Wert
        # 262143 erreichen und benötigt mehr als 16-Bit.
        packed = keys32 * N + pos
        pair = tl.arange(0, N // 2)
        for stage in tl.static_range(1, LOG_N + 1): 
            # Jede Gruppe der Länge 2**stage enthält halb so viele Paare.
            # Ihre Richtung wechselt gruppenweise. Die letze Gruppe steigt an.
            ascending = (pair & (1 << (stage - 1))) == 0
            for step in tl.static_range(stage):
                packed = _compare_pairs(packed, ascending, N, 1 << (stage - 1 - step))
        
        # Die Ausgabepuffer speichern Schlüssel und IDs wieder getrent als int16.
        tl.store(values + offsets, packed // N)
        tl.store(ids + offsets, packed % N)

    @triton.jit
    def _rank_kernel(keys, values, ids, N: tl.constexpr, TARGETS: tl.constexpr):
        # Jedes Programm zählt für 16 Schlüssel einer Liste der Vorgänger unter
        # allen N Schlüsseln. Alle Programme laufen im selben Kernel.
        row = tl.program_id(1) * N
        i = tl.arange(0, N)
        j = tl.program_id(0) * TARGETS + tl.arange(0, TARGETS)
        source = tl.load(keys + row + i).to(tl.int32) * N + i
        key = tl.load(keys + row + j).to(tl.int32)
        target = key * N + j
        # Bei gleichen Schlüsseln entscheiden die IDs die Sortierreihenfolge
        smaller = source[None, :] < target[:, None]
        rank = tl.sum(smaller.to(tl.int32), axis=1)
        tl.store(values + row + rank, key)
        tl.store(ids + row + rank, j)

def bitonic_triton(keys, num_warps):
    """Startet das gesamte Bitonic-Netz für B Listen in einem GPU-Kernel."""
    batch, n = keys.shape
    values = torch.empty_like(keys)
    ids = torch.empty_like(keys)
    _bitonic_kernel[(batch,)](
        keys, values, ids, N=n, LOG_N=n.bit_length() - 1, num_warps=num_warps
    )
    return values, ids

def rank_triton(keys, num_warps):
    """Vergleicht alle Paare ohne einen globalen B*n*n-Differenztensor."""
    batch, n = keys.shape
    values = torch.empty_like(keys)
    ids = torch.empty_like(keys)
    _rank_kernel[(n // RANK_TARGETS, batch)](
        keys, values, ids, N=n, TARGETS=RANK_TARGETS, num_warps=num_warps
    )
    return values, ids

# Vorbereitung und Korrektheitsprüfung außerhalb der Zeitmessung

def reference(data):
    """Ermittelt auf der CPU die sortierten Werte und die stabile Reihenfolge ihrer IDs."""
    ids = np.argsort(data, axis=1, kind="stable")
    return np.take_along_axis(data, ids, axis=1), ids

def check_result(name, result, data, expected):
    if name == "add":
        if result.item() != 2 * int(data[0, 0]):
            raise AssertionError("Falsches Ergebnis der Addition")
        return "add_ok"

    values, ids = result
    id_dtype = torch.int64 if name == "torch.sort" else torch.int16
    if values.dtype != torch.int16 or ids.dtype != id_dtype:
        raise AssertionError(f"Falscher Datentyp bei {name}")
    if not np.array_equal(values.cpu().numpy(), expected[0]):
        raise AssertionError(f"Falsche Sortierung bei {name}")
    if not np.array_equal(ids.cpu().numpy(), expected[1]):
        raise AssertionError(f"Falsche Reihenfolge der ursprünglichen IDs bei {name}")
    return "values_ids_ok"

def prepare_jobs(data):
    """Erstellt alle Aufrufe, zeichnet die Graphen auf und prüft das Ergebnis"""
    batch, n = data.shape
    keys = torch.tensor(data, device=DEVICE)
    eager = make_sorters(keys)
    kernels = {"bitonic": bitonic_triton, "rank": rank_triton}
    jobs = {}
    # Erst hier wird jeder geplanten Variante ihr Aufruf zugeordnet.
    for name, mode in active_order(n, batch):
        if mode == "eager":
            jobs[name, mode] = eager[name]
        elif mode == "graph":
            jobs[name, mode] = Replay(eager[name])
        else:
            jobs[name, mode] = partial(kernels[name], keys, TRITON_CONFIGS[n, batch])

    # Der CUDA-Graph nutzt feste Adressen.
    tests = [255 - data, data]
    if (n, batch) in TRITON_CONFIGS:
        ties = np.full_like(data, 255)
        ties[1] = 0
        ties[2] = np.resize([255, 0, 0, 255], n)
        tests.insert(0, ties)
    for sample in tests:
        keys.copy_(torch.as_tensor(sample, device=DEVICE))
        expected = reference(sample)
        for key, job in jobs.items():
            result = repeat_sort(job, 2)
            check_result(key[0], result, sample, expected)
            if key[0] == "add":
                result.fill_(-1) # Beim nächsten Test muss die Addition neu rechnen.
            if not np.array_equal(keys.cpu().numpy(), sample):
                raise AssertionError(f"{LABELS[key]} hat die Eingabe verändert")
    return jobs

# Aufwärmen und Wiederholungszahl R je Variante
      
def repeat_sort(sort, repetitions):
    """Führt R Aufrufe ohne Zwischenprüfung aus. Nur der letzte Batch wird geprüft."""
    for _ in range(repetitions):
        result = sort()
    return result

def time_batches(sort, count):
    """Misst die Dauer eines Vorlaufs einschließlich der noch ausstehenden GPU-Arbeit."""
    torch.cuda.synchronize(DEVICE)
    start = time.perf_counter()
    repeat_sort(sort, count)
    torch.cuda.synchronize(DEVICE)
    return time.perf_counter() - start

def calibrate(jobs, order):
    """Schätzt R je Variante. Vorläufe und Aufwärmrunden gehen in keine Statistik ein."""
    counts = {}
    for key in order:
        # Vier Aufrufe sind der Standardwert für die Zeitschätzung. Bei schnellen 
        # Varianten wird die Zahl erhöht, bis der Vorlauf mindestens 0,5 s dauert.
        count = 4
        elapsed = time_batches(jobs[key], count)
        while elapsed < 0.5:
            count *= 2
            elapsed = time_batches(jobs[key], count)
        counts[key] = max(1, round(TARGET_S*count / elapsed))

    # Nach jedem Aufwärmlauf wird R anhand der beobachteten Dauer angepasst.
    # Anschlißend bleibt R innerhalb einer gültigen Messreihe konstant.
    for index in range(WARMUP_ROUNDS):
        for key in round_order(index, order):
            count = counts[key]
            elapsed = time_batches(jobs[key], count)
            counts[key] = max(1, round(TARGET_S * count / elapsed))
    return counts

# Energiemessung mit dem NVML-Zähler

def text(value):
    return value.decode() if isinstance(value, bytes) else str(value)

def gpu_handle(nv, device):
    """Ordnet der CUDA-GPU über ihre UUID den passenden NVML-Energiezähler zu."""
    # Die GPU-Indizes im Container können von der NVML-Energiezähler abweichen.
    uuid = getattr(torch.cuda.get_device_properties(device), "uuid", None)
    if uuid:
        uuid = "GPU-" + text(uuid).removeprefix("GPU-")
        handle = nv.nvmlDeviceGetHandleByUUID(uuid)
        if text(nv.nvmlDeviceGetUUID(handle)).lower() != uuid.lower():
            raise RuntimeError("CUDA and NVML melden verschiedene GPUs.")
        return handle
    if torch.cuda.device_count() == nv.nvmlDeviceGetCount() == 1:
        return nv.nvmlDeviceGetHandleByIndex(0)
    raise RuntimeError("Die GPU lässt sich nicht eindeutig dem NVML-Zähler zuordnen.")

def read_counter(nv, handle):
    """Liest den kumulierten Energiezähler in mJ und schätzt den Zeitpunkt der Abfrage."""
    t0 = time.perf_counter()
    try:
        mj = nv.nvmlDeviceGetTotalEnergyConsumption(handle)
    except (nv.NVMLError, AttributeError) as exc:
        raise RuntimeError(f"NVML Energiezähler nicht verfügbar: {exc}") from exc
    t1 = time.perf_counter()
    if mj is None or not 0 <= mj < 2**64 - 1:
        raise RuntimeError("Ungültiger NVML-Zählerstand.")
    # Der genaue Ablesezeitpunkt innerhalb des NVML-Aufrufs ist unbekannt.
    return mj, (t0 + t1) / 2

def measure(nv, handle, job, *args): 
    """Begrenzt die Messsung mit zwei Zählerständen bei jeweils synchronisierter GPU."""
    torch.cuda.synchronize(DEVICE)
    # Die lokale Uhrzeit dient dem Abgleich mit dem separaten nvidia-smi-Protokoll.
    start_local = datetime.now().astimezone().isoformat(timespec="milliseconds")
    start_mj, start_s = read_counter(nv, handle)
    started = time.perf_counter()
    result = job(*args)
    torch.cuda.synchronize(DEVICE)
    work_s = time.perf_counter() - started
    end_mj, end_s = read_counter(nv, handle)
    end_local = datetime.now().astimezone().isoformat(timespec="milliseconds")
    if end_mj <= start_mj or end_s <= start_s or work_s <= 0:
        raise RuntimeError("Energiezähler oder Zeitmessung ist nicht fortgeschritten.")

    # work_s umfasst Aufrufe und Wartezeit bis zur Fertigstellung. counter_s
    # umfasst das Zählerintervall, auf das sich auch die Bruttoenergie bezieht.
    return {
        "start_local": start_local, 
        "end_local": end_local, 
        "work_s": work_s, 
        "counter_s": end_s - start_s, 
        "start_mj": start_mj, 
        "end_mj": end_mj, 
        "gross_j": (end_mj - start_mj) / 1000, 
    }, result

def idle_power(nv, handle, phase, report):
    """Wartet die Beruhigungszeit ab und bestimmt anschließend die Leerlaufleistung aus ΔE/Δt."""
    torch.cuda.synchronize(DEVICE)
    report(f"Leerlauf {phase}: {SETTLE_S} s warten, dann {IDLE_S} s messen")
    time.sleep(SETTLE_S)
    idle, _ = measure(nv, handle, time.sleep, IDLE_S)
    watts = idle["gross_j"] / idle["counter_s"]
    report(f"Leerlauf {phase}: {idle['gross_j']:.3f} J / {idle['counter_s']:.6f} s"
           f" = {watts:.5f} W\n")
    return watts

def derive_metrics(row, before_w, after_w):
    """Zieht  die geschätzte Leerlaufenergie für die Dauer des Zählerintervalls ab."""
    row["idle_before_w"] = before_w
    row["idle_after_w"] = after_w
    row["idle_w"] = (before_w + after_w) / 2
    row["idle_j"] = row["idle_w"] * row["counter_s"]
    row["net_j"] = row["gross_j"] - row["idle_j"]
    row["net_power_w"] = row["net_j"] / row["counter_s"]
    row["time_per_call_s"] = row["work_s"] / row["R"]
    row["energy_per_call_j"] = row["net_j"] / row["R"]

    # Die Kontrolloperation verarbeitet keine Listen. Ihre Listenbezogenen
    # Kennzahlen bleiben deshalb in der CSV-Datei leer.
    if row["sorter"] == "add":
        row["time_per_batch_s"] = row["time_per_list_s"] = None
        row ["energy_per_list_j"] = row["energy_per_element_j"] = None
    else:
        # Ein Aufruf verarbeitet B Listen parallel. Die Zeit pro Liste ist ein
        # Durchschnitt aus dem Batchdurchsatz, keine einzeln gemessene Latenz.
        row["time_per_batch_s"] = row["time_per_call_s"]
        row["time_per_list_s"] = row["time_per_batch_s"] / row["batch_size"]
        row["energy_per_list_j"] = row["energy_per_call_j"] / row["batch_size"]
        row["energy_per_element_j"] = row["energy_per_list_j"] / row["list_length"]


def measure_batch(nv, handle, data, report, session_id, gpu_uuid):
    """Pro Konfiguration zehn Runden mit je einem Messlauf pro aktiver Variante."""
    batch, n = data.shape
    report(f"Listenlänge n = {n}, Batchgröße B = {batch}\n")
    expected = reference(data)
    jobs = prepare_jobs(data)
    order = tuple(jobs)
    before = idle_power(nv, handle, "vorher", report)
    counts = calibrate(jobs, order)

    rows = []
    while len(rows) < ROUNDS * len(order):
        index, position = divmod(len(rows), len(order))
        key = round_order(index, order)[position]
        name, mode = key
        r = counts[key]
        measured, result = measure(nv, handle, repeat_sort, jobs[key], r)

        # Erst nach der Endablesung den letzten Batch auf der CPU prüfen.
        try:
            check = check_result(name, result, data, expected)
        except AssertionError as exc:
            report(f"FEHLER | {LABELS[key]} Lauf {index + 1} | {exc}")
            raise
        del result

        # Bei zu kurzen Läufen R erhöhen und alle Varianten der Konfiguration neu messen.
        if measured["work_s"] < MIN_S:
            counts[key] = math.ceil(r * TARGET_S / measured["work_s"])
            rows.clear()
            report(f"Lauf zu kurz. Konfiguration verworfen. Neustart mit {LABELS[key]} R={counts[key]}.")
            continue
        rows.append({
            "session_id": session_id, 
            "gpu_uuid": gpu_uuid, 
            "key_dtype": str(data.dtype), 
            "list_length": n, 
            "batch_size": batch, 
            "input_family": INPUT_FAMILY, 
            "sorter": name, 
            "mode": mode, 
            "round": index + 1, 
            "position": position + 1, 
            "R": r, 
            "check": check,
            **measured,
        })
        report(f"{LABELS[key]:24} Lauf {index + 1:2}/{ROUNDS} (R={r}): "
               f"{measured['gross_j']:.3f} J brutto in {measured['counter_s']:.6f} s")

    report()
    after = idle_power(nv, handle, "nachher", report)
    idle_w = (before + after) / 2
    report(f"Mittlere Leerlaufleistung: ({before:.5f} W + {after:.5f} W) / 2 = {idle_w:.5f} W\n")
    report("Nettoenergie = Bruttoenergie - mittlere Leerlaufleistung * Zählerintervall\n")
    for row in rows:
        derive_metrics(row, before, after)
        label = LABELS[row["sorter"], row["mode"]]
        report(f"{label:24} Lauf {row['round']:2}: {row['gross_j']:.3f} J "
               f"- {idle_w:.5f} W * {row['counter_s']:.6f} s = {row['net_j']:.3f} J")
    return rows

def summarize(rows, report):
    """Fasst nur vollständige Reihen derselben Konfiguration, GPU und Sitzung zusammen."""
    fields = ("session_id", "gpu_uuid", "key_dtype", "list_length", "batch_size", "input_family", 
              "idle_before_w", "idle_after_w", "idle_w")
    if not rows:
        raise ValueError("Die Messreihe ist leer.")
    order = active_order(rows[0]["list_length"], rows[0]["batch_size"])
    if len(rows) != ROUNDS * len(order) or any(
        len({r[field] for r in rows}) != 1 for field in fields
    ):
        raise ValueError("Die Messreihe ist unvollständig oder enthält unterschiedliche Messbedingungen.")
    summary = []
    report("\nMittelwerte der gültigen Messläufe")
    columns = "{:<18} {:>11} {:>9} {:>11} {:>10} {:>7}  {:>7}"
    header = columns.format("Sortierer", "µs/Batch", "µs/Liste", "µJ/Liste", "µJ/Element", "P [W]", "Korrekt")
    report(header)
    report("-"*len(header))
    control_table = ""

    for name, mode in order:
        group = [r for r in rows if (r["sorter"], r["mode"]) == (name, mode)]
        expected_check = "add_ok" if name == "add" else "values_ids_ok"
        if (sorted(r["round"] for r in group) != list(range(1, ROUNDS + 1))
            or len({r["R"] for r in group}) != 1
            or any (r["check"] != expected_check for r in group)):
            raise ValueError(f"Messreihe unvollständig oder uneinheitlich für {LABELS[name, mode]}")
        stats = {field: group[0][field] for field in fields}
        stats.update(sorter=name, mode=mode, runs=len(group), R=group[0]["R"], 
                     checks_ok=len(group), check=expected_check)
        for metric in ("time_per_call_s", "energy_per_call_j", "time_per_batch_s", 
                       "time_per_list_s", "energy_per_list_j", "energy_per_element_j"):
            values = [r[metric] for r in group]
            stats[f"mean_{metric}"] = None if values[0] is None else statistics.mean(values)
            stats[f"sd_{metric}"] = None if values[0] is None else statistics.stdev(values)

        # Gesamtenergie geteilt durch Gesamtzeit gewichtet längere Läufe stärker.
        power = sum(r["net_j"] for r in group) / sum(r["counter_s"] for r in group)
        stats["mean_net_power_w"] = power
        stats["sd_net_power_w"] = statistics.stdev(r["net_power_w"] for r in group)
        stats["energy_cv_pct"] = None
        if any(r["net_j"] <= 0 for r in group):
            report(f"Leerlaufkorrektur prüfen: Nettoenergie ≤ 0 für {LABELS[name, mode]}")
        elif name != "add":
            stats["energy_cv_pct"] = (100 * stats["sd_energy_per_list_j"] /
                                      stats["mean_energy_per_list_j"])
        
        summary.append(stats)
        label = LABELS[name, mode]
        correct = f"{stats['checks_ok']}/{ROUNDS}"
        if name == "add":
            # Die Addition sortiert keine Listen. Ihre Werte separat pro Aufruf anzeigen.
            control = "{:<24}  {:>15}  {:>19}  {:>7}  {:>7}"
            add_header = control.format("Kontrolloperation", "µs/Aufruf", "µJ/Aufruf", "P [W]", "Korrekt")
            add_row = control.format(
                label, f"{1e6 * stats['mean_time_per_call_s']:.3f}", 
                f"{1e6 * stats['mean_energy_per_call_j']:.3f}", f"{power:.2f}", correct,
            )
            control_table = f"\n{add_header}\n{'-'*len(add_header)}\n{add_row}"
        else:
            report(columns.format(
                label, f"{1e6 * stats['mean_time_per_batch_s']:.3f}",
                f"{1e6 * stats['mean_time_per_list_s']:.4f}",
                f"{1e6 * stats['mean_energy_per_list_j']:.4f}",
                f"{1e6 * stats['mean_energy_per_element_j']:.5f}", f"{power:.2f}", correct,
            ))

    if control_table:
        report(control_table)
    return summary

# Dateien und Telemtrie

def append_csv(path, rows):
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        if new:
            writer.writeheader()
        writer.writerows(rows)

def metadata(nv, handle, created, inputs):
    """Dokumentiert Gerät, Daten und Messbedingungen einmal pro Sitzung."""
    return {
        "session_id": created.strftime("%Y%m%d_%H%M%S_%fZ"), 
        "created_utc": created.isoformat(), 
        "gpu": text(nv.nvmlDeviceGetName(handle)), 
        "gpu_uuid": text(nv.nvmlDeviceGetUUID(handle)), 
        "driver": text(nv.nvmlSystemGetDriverVersion()), 
        "allocation_note": "Exklusive GPU-Zuteilung - JupyterHub-Administration HS Bochum",
        "python": platform.python_version(), 
        "numpy": np.__version__, 
        "torch": str(torch.__version__), 
        "cuda": torch.version.cuda, 
        "triton": triton.__version__, 
        "key_dtype": "int16", 
        "input_seed": INPUT_SEED, 
        "input_family": INPUT_FAMILY, 
        "input_int16_sha256": {n: hashlib.sha256(x.tobytes()).hexdigest() for n, x in inputs.items()}, 
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 
        "list_lengths": LIST_LENGTHS, 
        "batch_sizes": BATCH_SIZES, 
        "triton_configs": [{"list_length": n, "batch_size": b, "num_warps": w}
                           for (n, b), w in TRITON_CONFIGS.items()],
        "energy_source": "nvmlDeviceGetTotalEnergyConsumption (mJ)", 
        "rounds": ROUNDS, "target_seconds": TARGET_S, "minimum_seconds": MIN_S,
        "discarded_warmup_rounds": WARMUP_ROUNDS, "diagnostic_interval_ms": POLL_MS,
        "settle_seconds": SETTLE_S, "idle_seconds": IDLE_S,
    }

def telemetry_command(uuid):
    """Prüft die Sensoren der zugeordneten GPU vor der Messung."""
    cmd = ["nvidia-smi", "-i", uuid, "--query-gpu=timestamp,power.draw,clocks.sm,temperature.gpu",
           "--format=csv,noheader,nounits"]
    sample = subprocess.check_output(cmd, text=True, timeout=15).strip().split(",")
    if len(sample) != 4 or not all(math.isfinite(float(x)) for x in sample[1:]):
        raise RuntimeError(f"Unvollständige GPU-Telemetrie: {sample}")
    return cmd

@contextmanager
def telemetry(folder, uuid):
    """Die Leistungswerte dienen nur der Diagnose. Die Enegie liefert den NVML-Zähler."""
    command = telemetry_command(uuid)
    if shutil.which("stdbuf"):
        command = ["stdbuf", "-oL", *command]
    with (folder / "gpu_telemetry.csv").open("x", encoding="utf-8") as log:
        print("timestamp_local,power_w,sm_clock_mhz,temperature_c", file=log, flush=True)
        process = subprocess.Popen([*command, "-lms", str(POLL_MS)], stdout=log)
        try:
            yield process
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

# Messung starten und Ergebnisse nach jeder Konfiguration sichern

@torch.inference_mode()
def run(check_only=False):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-fähiges PyTorch und eine GPU werden benötigt.")
    if triton is None or os.environ.get("TRITON_INTERPRET") == "1":
        raise RuntimeError("Für beide GPU-Kernel wird Triton ohne Interpreter benötigt.")
    try:
        import pynvml as nv
    except ImportError as exc:
        raise RuntimeError("NVML fehlt. Installation mit Python python -m pip install nvidia-ml-py") from exc

    torch.cuda.set_device(DEVICE)
    inputs = load_inputs()
    configs = list(product(LIST_LENGTHS, BATCH_SIZES))
    nv.nvmlInit()
    try:
        handle = gpu_handle(nv, DEVICE)
        start_mj, _ = read_counter(nv, handle)

        # Vor dem langen Experiment die drei Triton-Fälle und die größten Batches testen.
        # --gpu-check testet alle Konfigurationen uns startet keine Messreihe.
        tests = configs if check_only else [*TRITON_CONFIGS, (4096,256), (4096,2048)]
        for n, batch in tests:
            try:
                prepare_jobs(inputs[n][:batch])
                torch.cuda.synchronize(DEVICE)
                torch.cuda.empty_cache()
            except (AssertionError, RuntimeError) as exc:
                raise RuntimeError(f"GPU-Test für n={n}, B={batch} fehlgeschlagen: {exc}") from exc
        if read_counter(nv, handle)[0] <= start_mj:
            raise RuntimeError("Der NVML-Energiezähler ist nicht gestiegen.")
        if check_only:
            telemetry_command(text(nv.nvmlDeviceGetUUID(handle)))
            print(f"GPU-Test bestanden: {len(configs)} Konfigurationen, NVML and Telemetrie.")
            return

        meta = metadata(nv, handle, datetime.now(UTC), inputs)
        folder = ROOT / "results" / "gpu" / meta["session_id"]
        folder.mkdir(parents=True)
        (folder / "gpu_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        with (
            (folder / "gpu_terminal.txt").open("x", encoding="utf-8") as log, 
            telemetry(folder, meta["gpu_uuid"]) as monitor, 
        ):
            def report(line=""):
                print(line, flush=True)
                print(line, file=log, flush=True)

            for i, (n, batch) in enumerate(configs, 1):
                report(f"Konfiguration {i}/{len(configs)}\n")
                rows = measure_batch(nv, handle, inputs[n][:batch], report, 
                                     meta["session_id"], meta["gpu_uuid"])
                summary = summarize(rows, report)
                if monitor.poll() is not None:
                    raise RuntimeError("Die Aufzeichnung mit nvidia-smi wurde unterbrochen.")
                append_csv(folder / "gpu_runs.csv", rows)
                append_csv(folder / "gpu_summary.csv", summary)
                report("-" * 48)
    finally:
        nv.nvmlShutdown()

def self_test():
    """Prüft die PyTorch-Sortierer, den Messplan und die Leerlaufkorrektur ohne GPU."""
    for n, inputs in load_inputs().items():
        data = inputs[:4].copy()
        data[0] = 255
        data[1] = np.resize([255, 0, 0, 255], n)
        keys = torch.tensor(data)
        expected = reference(data)
        for name, job in make_sorters(keys).items():
            check_result(name, job(), data, expected)
            np.testing.assert_array_equal(keys.numpy(), data)
    for n, batch in product(LIST_LENGTHS, BATCH_SIZES):
        order = active_order(n, batch)
        schedule = [round_order(i, order) for i in range(ROUNDS)]
        if schedule[0] != order or any(set(row) != set(order) for row in schedule):
            raise AssertionError(f"Fehler im Messplan bei n={n}, B={batch}")
        for key in order:
            if statistics.mean(row.index(key) for row in schedule) != (len(order) - 1) / 2:
                raise AssertionError(f"Ungleich verteilte Positionen für {key}")

    row = {"list_length": 256, "batch_size": 32, "R": 10, "sorter": "rank", 
           "work_s": 5, "counter_s": 5.1, "gross_j": 512.2}
    derive_metrics(row, 20, 24)
    np.testing.assert_allclose(row["net_j"], 400)
    np.testing.assert_allclose(row["time_per_batch_s"], 0.5)
    np.testing.assert_allclose(row["energy_per_element_j"], 400 / (320*256))
    print("CPU-Test bestanden: Sortierung, stabile IDs, Messplan und Leerlaufkorrektur.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    checks=parser.add_mutually_exclusive_group()
    checks.add_argument("--self-test", action="store_true", help="Nur CPU-Test ausführen")
    checks.add_argument("--gpu-check", action="store_true", help="Nur GPU-Test ausführen")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        run(check_only=args.gpu_check)
