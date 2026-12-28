# -*- coding: utf-8 -*-
"""Kiểm chứng mẫu code của BAMBOO-1: trích từ câu trả lời thật rồi biên dịch/chạy thử."""
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = ROOT / "target" / "release" / "bamboo.exe"
WORK = pathlib.Path(tempfile.mkdtemp(prefix="bamboo_verify_"))
MEM = WORK / "mem.tsv"

TASKS = {
    "hello": "viết code in hello world",
    "fibonacci": "viết hàm fibonacci",
    "factorial": "viết hàm tính giai thừa",
    "prime": "viết hàm kiểm tra số nguyên tố",
    "reverse": "viết hàm đảo ngược chuỗi",
    "sort": "viết hàm sắp xếp mảng",
    "max": "viết hàm tìm giá trị lớn nhất trong mảng",
    "fizzbuzz": "viết chương trình fizzbuzz",
    "gcd": "viết hàm tìm ước chung lớn nhất",
    "leapyear": "viết hàm kiểm tra năm nhuận",
    "binarysearch": "viết hàm tìm kiếm nhị phân",
}
LANGS = {
    "rust": "rust",
    "python": "python",
    "javascript": "javascript",
    "cpp": "c++",
    "c": "c",
    "java": "java",
    "go": "go",
}
EXT = {"rust": ".rs", "python": ".py", "javascript": ".js", "cpp": ".cpp", "c": ".c", "java": ".java", "go": ".go"}

env = dict(os.environ)
env["BAMBOO_MEMORY"] = str(MEM)
cargo_bin = os.path.normpath(os.path.expanduser("~/.cargo/bin"))
if cargo_bin not in env.get("PATH", ""):
    env["PATH"] = cargo_bin + os.pathsep + env.get("PATH", "")
env["PYTHONIOENCODING"] = "utf-8"
RUSTC = shutil.which("rustc", path=env["PATH"]) or os.path.join(cargo_bin, "rustc.exe")


def ask(query):
    out = subprocess.run([str(BIN), "--ask", query], capture_output=True, env=env)
    return out.stdout.decode("utf-8", errors="replace")


def extract(answer, lang):
    m = re.search(r"```(\w+)\n(.*?)\n```", answer, re.S)
    if not m:
        return None, None
    return m.group(1), m.group(2)


def run_code(lang, code, task):
    d = WORK / f"{lang}_{task}"
    d.mkdir(parents=True, exist_ok=True)
    src = d / f"main{EXT[lang]}"
    src.write_text(code, encoding="utf-8")
    if lang == "rust":
        exe = d / "main.exe"
        c = subprocess.run([RUSTC, "-O", "--edition", "2021", str(src), "-o", str(exe)], capture_output=True, env=env)
        if c.returncode != 0:
            return False, "compile: " + c.stderr.decode("utf-8", errors="replace")[:400]
        r = subprocess.run([str(exe)], capture_output=True)
        out = r.stdout.decode("utf-8", errors="replace")
        return r.returncode == 0 and check(task, out), out
    if lang == "python":
        r = subprocess.run([sys.executable, str(src)], capture_output=True, env=env)
        out = r.stdout.decode("utf-8", errors="replace")
        if r.returncode != 0:
            return False, "runtime: " + r.stderr.decode("utf-8", errors="replace")[:300]
        return check(task, out), out
    if lang == "javascript":
        node = shutil.which("node")
        if not node:
            return None, "không tìm thấy node"
        r = subprocess.run([node, str(src)], capture_output=True)
        out = r.stdout.decode("utf-8", errors="replace")
        if r.returncode != 0:
            return False, "runtime: " + r.stderr.decode("utf-8", errors="replace")[:300]
        return check(task, out), out
    return None, "không có trình biên dịch trong môi trường"


def check(task, out):
    """Đối chiếu kết quả chạy với đáp án mong đợi của từng bài."""
    lines = [l.strip() for l in out.strip().splitlines() if l.strip()]
    if not lines:
        return False
    if task == "hello":
        return lines[0] == "Hello, World!"
    if task == "fibonacci":
        return lines[0] == "0 1 1 2 3 5 8 13 21 34"
    if task == "factorial":
        return "3628800" in out
    if task == "prime":
        return [int(x) for x in re.findall(r"\d+", out)] == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
    if task == "reverse":
        return lines[0] == "oàhc nix"
    if task == "sort":
        return [int(x) for x in re.findall(r"\d+", out)] == [1, 2, 5, 5, 6, 9]
    if task == "max":
        return lines[0] == "9" or lines[0].endswith("9")
    if task == "fizzbuzz":
        return len(lines) == 100 and lines[0] == "1" and lines[2] == "Fizz" and lines[4] == "Buzz" and lines[14] == "FizzBuzz" and lines[99] == "Buzz"
    if task == "gcd":
        return lines[0] == "6"
    if task == "leapyear":
        joined = " ".join(lines).lower()
        years_ok = all(y in joined for y in ("1900", "2000", "2024", "2025"))
        return years_ok and ("false" in joined or "khong nhuan" in joined or "không nhuận" in joined)
    if task == "binarysearch":
        return lines[0] in ("Some(3)", "3") and lines[1] in ("None", "-1")
    return False


total = 0
extracted = {l: 0 for l in LANGS}
ok = {l: 0 for l in ("rust", "python", "javascript")}
fails = []
samples = {}
for task, base in TASKS.items():
    for lang, name in LANGS.items():
        q = f"{base} bằng {name}"
        ans = ask(q)
        total += 1
        fence, code = extract(ans, lang)
        expected_fence = {"cpp": "cpp"}.get(lang, lang)
        if fence != expected_fence or not code:
            fails.append(f"[{lang}/{task}] không trích được code (fence={fence!r}) từ: {q}\n{ans[:200]}")
            continue
        extracted[lang] += 1
        if lang in ok:
            res, detail = run_code(lang, code, task)
            if res:
                ok[lang] += 1
                samples[(lang, task)] = detail.strip().splitlines()[0] if detail.strip() else ""
            else:
                fails.append(f"[{lang}/{task}] sai kết quả/lỗi chạy: {detail[:300]}")

print(f"Tổng yêu cầu: {total}")
print("Trích được code:", ", ".join(f"{l}={extracted[l]}/{len(TASKS)}" for l in LANGS))
print("Chạy thử thật (rustc / python / node):", ", ".join(f"{l}={ok[l]}/{len(TASKS)}" for l in ok))
for key in [("rust", "factorial"), ("python", "prime"), ("javascript", "reverse"), ("rust", "sort"), ("python", "gcd")]:
    print(f"  mẫu {key[0]}/{key[1]}: {samples.get(key, '')[:70]}")
if fails:
    print(f"\nLỖI ({len(fails)}):")
    for f in fails[:20]:
        print(" -", f)
else:
    print("\nKhông có lỗi.")
shutil.rmtree(WORK, ignore_errors=True)
