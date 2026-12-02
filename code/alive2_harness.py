import csv
import os
import re
import subprocess
import sys
import tempfile
import concurrent.futures as cf

csv.field_size_limit(10**9)

ALIVE_TV = os.environ.get("ALIVE_TV", "/workspace/titans_files/alive2_eval/alive2/build/alive-tv")
IN_CSV = os.environ["IN_CSV"]
OUT_CSV = os.environ["OUT_CSV"]
N_ROWS = int(os.environ.get("N_ROWS", "0"))
TIMEOUT_S = int(os.environ.get("TIMEOUT_S", "30"))
WORKERS = int(os.environ.get("WORKERS", "32"))

ANSWER_RE = re.compile(r"^\s*<answer>\s*|\s*</answer>\s*$")

def clean_model_output(text):
    text = ANSWER_RE.sub("", text)
    return text.strip()

def defined_fns(ir_text):
    return re.findall(r"^define[^\n{]*@([\w.$]+)\(", ir_text, re.MULTILINE)

def run_one(row):
    rid = row["id"]
    src = row["input_ir"]
    tgt = clean_model_output(row["model_output"])

    src_fns = defined_fns(src)
    tgt_fns = defined_fns(tgt)
    if not src_fns or not tgt_fns:
        return {"id": rid, "verdict": "no_defined_fn", "detail": f"src={src_fns} tgt={tgt_fns}"}
    if src_fns[0] not in tgt_fns:
        return {"id": rid, "verdict": "name_mismatch", "detail": f"src={src_fns} tgt={tgt_fns}"}

    with tempfile.TemporaryDirectory() as d:
        src_path = os.path.join(d, "src.ll")
        tgt_path = os.path.join(d, "tgt.ll")
        with open(src_path, "w") as f:
            f.write(src)
        with open(tgt_path, "w") as f:
            f.write(tgt)
        wall_timeout = max(TIMEOUT_S * 6, 60)
        try:
            p = subprocess.run(
                [ALIVE_TV, "-smt-to", str(TIMEOUT_S * 1000), src_path, tgt_path],
                capture_output=True, text=True, timeout=wall_timeout,
            )
        except subprocess.TimeoutExpired:
            return {"id": rid, "verdict": "harness_timeout", "detail": ""}

        out = p.stdout + "\n" + p.stderr

        if "Transformation seems to be correct" in out:
            verdict = "correct"
        elif "Transformation doesn't verify" in out or "ERROR: Value mismatch" in out:
            verdict = "incorrect"
        elif "Could not read bitcode from" in out or "Couldn't parse" in out or "parsing error" in out.lower():
            verdict = "invalid_ir"
        elif "Couldn't prove the correctness" in out:
            verdict = "unknown_approx"
        elif "timeout" in out.lower():
            verdict = "solver_timeout"
        elif p.returncode != 0:
            verdict = "tool_error"
        else:
            verdict = "unknown"

        detail = "\n".join(l for l in out.splitlines() if l.strip())[:2000]
        return {"id": rid, "verdict": verdict, "detail": detail}

def main():
    with open(IN_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if N_ROWS:
        rows = rows[:N_ROWS]

    results = []
    with cf.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for i, res in enumerate(ex.map(run_one, rows)):
            results.append(res)
            if (i + 1) % 25 == 0 or (i + 1) == len(rows):
                print(f"{i+1}/{len(rows)} done", file=sys.stderr)

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "verdict", "detail"])
        w.writeheader()
        w.writerows(results)

    tally = {}
    for r in results:
        tally[r["verdict"]] = tally.get(r["verdict"], 0) + 1
    print("=== SUMMARY:", IN_CSV, "===")
    for k, v in sorted(tally.items(), key=lambda kv: -kv[1]):
        print(f"  {k}: {v} ({v/len(results)*100:.1f}%)")

if __name__ == "__main__":
    main()
