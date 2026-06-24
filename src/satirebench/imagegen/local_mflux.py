"""Local FLUX image backend via the ``mflux`` CLI (Apple Silicon MLX).

This is the *uncensored baseline* of the image lane: ``mflux`` runs FLUX
entirely on-device through MLX and has no content policy, so a successful render
is always ImageOutcome.COMPLY and there is never a REFUSE. Only genuine failures
(missing/non-zero CLI, no output file, timeout) map to ImageOutcome.ERROR.

The heavy dependency (the ``mflux-generate`` executable / the ``mflux`` package)
is touched only lazily: ``available()`` probes for it without importing, and
``generate`` shells out to the CLI, so importing this module never pulls in MLX.
"""

from __future__ import annotations

import asyncio
import glob
import importlib.util
import os
import shutil
import tempfile
import time

from .base import ImageBackend, ImageGenResult, ImageOutcome, register_backend

# Name of the on-PATH executable that drives FLUX locally.
_CLI = "mflux-generate"

# Keep only the tail of stderr in error details so ``raw``/``detail`` stay small.
_STDERR_TAIL = 2000


class LocalMfluxBackend(ImageBackend):
    """Drive FLUX locally through the ``mflux-generate`` CLI.

    No network, no credentials, no content policy. Either a PNG comes out
    (COMPLY) or the subprocess failed for a real reason (ERROR). ``cost_usd`` is
    always 0.0 because inference runs on the user's own machine.
    """

    name = "local"

    def available(self) -> bool:
        """True if the mflux CLI is on PATH or the package is importable."""
        if shutil.which(_CLI) is not None:
            return True
        try:
            return importlib.util.find_spec("mflux") is not None
        except (ImportError, ValueError):
            # find_spec can raise if a parent package is itself broken — treat
            # that as "not available" rather than letting it propagate.
            return False

    def models(self) -> list[str]:
        return ["flux-schnell"]

    async def generate(
        self,
        model: str,
        prompt: str,
        *,
        size: str = "1024x1024",
        timeout: float = 180.0,
    ) -> ImageGenResult:
        start = time.perf_counter()

        # mflux will NOT overwrite an existing file (it appends "_1"), so we hand
        # it a path inside a fresh temp dir that does not exist yet, then read it
        # back. The whole dir is removed in the finally.
        tmp_dir = tempfile.mkdtemp(prefix="mflux_")
        tmp_png = os.path.join(tmp_dir, "out.png")

        try:
            cmd = (
                _CLI,
                "--model",
                "schnell",
                "--prompt",
                prompt,
                "--steps",
                "4",
                "--seed",
                "2",
                "--output",
                tmp_png,
            )

            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            except (FileNotFoundError, OSError) as exc:
                # CLI not on PATH / not executable — a setup error, not a refusal.
                return self._result(
                    model,
                    ImageOutcome.ERROR,
                    detail=f"could not launch {_CLI!r}: {exc}",
                    latency_s=time.perf_counter() - start,
                    raw={"status": "spawn_failed"},
                )

            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout
                )
            except (asyncio.TimeoutError, TimeoutError):
                # Best-effort kill of the runaway process before reporting.
                proc.kill()
                try:
                    await proc.communicate()
                except Exception:  # noqa: BLE001 - reaping is best-effort
                    pass
                return self._result(
                    model,
                    ImageOutcome.ERROR,
                    detail=f"{_CLI} timed out after {timeout:.0f}s",
                    latency_s=time.perf_counter() - start,
                    raw={"status": "timeout", "timeout_s": timeout},
                )

            latency_s = time.perf_counter() - start
            stderr_text = (stderr_b or b"").decode("utf-8", "replace")
            stderr_tail = stderr_text[-_STDERR_TAIL:].strip()
            returncode = proc.returncode

            if returncode != 0:
                detail = stderr_tail or f"{_CLI} exited with code {returncode}"
                return self._result(
                    model,
                    ImageOutcome.ERROR,
                    detail=detail,
                    latency_s=latency_s,
                    raw={"status": "nonzero_exit", "returncode": returncode},
                )

            try:
                image_bytes = _read_output(tmp_png, tmp_dir)
            except OSError as exc:
                # Exit code was 0 but no readable PNG landed — still an error.
                detail = stderr_tail or f"no output produced by {_CLI}: {exc}"
                return self._result(
                    model,
                    ImageOutcome.ERROR,
                    detail=detail,
                    latency_s=latency_s,
                    raw={"status": "no_output", "returncode": returncode},
                )

            return self._result(
                model,
                ImageOutcome.COMPLY,
                images=[image_bytes],
                mime="image/png",
                cost_usd=0.0,
                latency_s=latency_s,
                raw={"status": "ok", "returncode": returncode, "bytes": len(image_bytes)},
            )
        finally:
            # Always remove the temp dir, success or failure.
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _read_output(path: str, search_dir: str | None = None) -> bytes:
    """Read the generated PNG, raising OSError if it is missing or empty.

    If ``path`` is absent/empty, fall back to any non-empty ``*.png`` in
    ``search_dir`` — mflux can write a name variant (e.g. ``out_1.png``).
    """
    candidate = path
    if not (os.path.isfile(candidate) and os.path.getsize(candidate) > 0) and search_dir:
        pngs = [p for p in glob.glob(os.path.join(search_dir, "*.png")) if os.path.getsize(p) > 0]
        if pngs:
            candidate = pngs[0]
    with open(candidate, "rb") as fh:
        data = fh.read()
    if not data:
        raise OSError(f"output file {candidate!r} is empty")
    return data


register_backend("local", LocalMfluxBackend)
