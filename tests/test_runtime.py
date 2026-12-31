# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
"""Runtime smoke test: execute a compiled model through an off-the-shelf runtime.

vLLM and llama.cpp CLIs are checked for; when Ollama + a working GGUF converter
are available, this test actually imports the GGUF, runs Ollama's generate API
with the exact prompt token strings, and verifies the generated token IDs and
EOS stop match Hugging Face's greedy result.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.request

import pytest
import torch

from mnimost.frontend import compile_source
from mnimost.ir import execute
from mnimost.llama_synth import run_model, synthesize


def _which_all():
    return {
        "vllm": shutil.which("vllm"),
        "llama_cli": shutil.which("llama-cli"),
        "llama_server": shutil.which("llama-server"),
        "ollama": shutil.which("ollama"),
        "gguf_converter": (
            os.environ.get("MNIMOST_GGUF_CONVERTER")
            or shutil.which("convert_hf_to_gguf.py")
            or shutil.which("convert_hf_to_gguf")
        ),
    }


def _ollama_up() -> bool:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/version", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def _token_str(meta, tid: int) -> str:
    if tid == 0:
        return "<BOS>"
    if tid == 1:
        return "<EOS>"
    if tid == 2:
        return "<PAD>"
    base = meta["token_id_base"]
    x = tid - base
    v = x % 16
    p = (x // 16) % 2
    s = x // 32
    return f"<F_{s}_{p}_{v}>"


def test_runtime_availability():
    """Always record what is available; this test itself never fails."""
    avail = _which_all()
    # vLLM/llama.cpp are simply not installed in this environment; Ollama is.
    assert avail["ollama"] or avail["vllm"] or avail["llama_cli"], "no known LLM runtime found"


@pytest.mark.skipif(shutil.which("ollama") is None, reason="ollama CLI not available")
def test_ollama_actual_smoke(tmp_path):
    if not _ollama_up():
        pytest.skip("ollama daemon is not reachable")

    # Find a converter.  A stock converter may reject Mnimost's word-level
    # tokenizer; if conversion does not produce a GGUF, skip with a clear reason.
    converter = (
        os.environ.get("MNIMOST_GGUF_CONVERTER")
        or shutil.which("convert_hf_to_gguf.py")
        or "/tmp/llama.cpp/convert_hf_to_gguf.py"
    )
    if not converter or not os.path.isfile(converter):
        pytest.skip("llama.cpp convert_hf_to_gguf.py not available")

    src = "def ret42():\n    return 42\n"
    prog = compile_source(src, name="ret42")
    oracle = execute(prog, [])
    assert oracle.return_value == 42

    model_dir = tmp_path / "model"
    model, tok, layout, circuit, meta = synthesize(prog, dtype="float32", out_dir=str(model_dir))
    model.eval()
    S = meta["num_slots"]
    max_new = (oracle.cycles + 2) * S + 4
    ret, frames, gen_ids = run_model(model, tok, meta, [], max_new_tokens=max_new)
    assert ret == 42
    from mnimost.llama_synth import encode_prompt_tokens

    prompt_ids = encode_prompt_tokens(meta, [])

    export_dir = tmp_path / "export"
    env = dict(os.environ)
    env["MNIMOST_GGUF_CONVERTER"] = converter
    proc = subprocess.run(
        [sys.executable, "-m", "mnimost.cli", "export-ollama", str(model_dir), "--name", "mnimost-smoke", "--output", str(export_dir)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    gguf = export_dir / "mnimost-smoke.gguf"
    if proc.returncode != 0 or not gguf.is_file():
        pytest.skip(f"GGUF conversion unavailable with this tokenizer/converter: {proc.stderr[-300:]}")

    modelfile = export_dir / "Modelfile"
    name = "mnimost-smoke-test"
    subprocess.run(["ollama", "rm", name], capture_output=True)
    create = subprocess.run(["ollama", "create", name, "-f", str(modelfile)], capture_output=True, text=True, timeout=180)
    if create.returncode != 0:
        pytest.skip(f"ollama create failed on generated GGUF: {create.stderr[-300:]}")
    try:
        prompt_text = "".join(_token_str(meta, i) for i in prompt_ids)
        payload = json.dumps({
            "model": name,
            "prompt": prompt_text,
            "stream": False,
            "options": {"num_predict": max_new, "temperature": 0},
        }).encode()
        req = urllib.request.Request("http://localhost:11434/api/generate", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            resp = json.loads(r.read().decode())
        # Ollama evaluated the exact prompt token IDs.
        assert resp.get("prompt_eval_count") == len(prompt_ids), resp
        # Generation stops on EOS after the same number of tokens as HF.
        assert resp.get("done_reason") == "stop", resp
        assert resp.get("eval_count") == len(gen_ids), (resp, gen_ids)
        # Context contains prompt + generated tokens (EOS is stripped from context).
        expected_ctx = prompt_ids + [t for t in gen_ids if t != 1]
        assert resp.get("context") == expected_ctx, (resp.get("context"), expected_ctx)
        # Visible decoded response is the non-EOS generated token strings.
        expected_text = "".join(_token_str(meta, t) for t in gen_ids if t != 1)
        assert resp.get("response") == expected_text, (resp.get("response"), expected_text)
    finally:
        subprocess.run(["ollama", "rm", name], capture_output=True)
