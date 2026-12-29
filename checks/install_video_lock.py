"""Coordinate the installed NInfer launcher with Studio's Windows byte range lock."""

from pathlib import Path
import shutil, sys, time


def install(path):
    marker = "# Studio GPU startup lock"
    before = path.read_bytes()
    source = before.decode("utf-8-sig").replace("\r\n", "\n")
    if marker in source:
        return
    lock = Path(__file__).resolve().parents[1] / ".handoff" / "handoff.lock"
    insert = r"""    # Studio GPU startup lock
    $studioLockFile = '__PATH__'
    [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($studioLockFile))
    $studioGpuLock = [IO.File]::Open($studioLockFile, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::ReadWrite)
    try { $studioGpuLock.Lock(0,1) }
    catch { throw 'Studio is using the GPU. Wait for the local model to return before launching another session.' }
""".replace("__PATH__", str(lock).replace("'", "''"))
    start = "    if (-not (Test-DesktopEngine)) {\n"
    release = "    if ($Check) { exit 0 }"
    end = "} finally {\n    foreach ($name in $savedEnv.Keys)"
    for a, b in [
        (start, insert + start),
        (release, "    $studioGpuLock.Dispose()\n    $studioGpuLock = $null\n" + release),
        (
            end,
            "} finally {\n    if ($studioGpuLock) { $studioGpuLock.Dispose() }\n    foreach ($name in $savedEnv.Keys)",
        ),
    ]:
        if source.count(a) != 1:
            raise ValueError("Unexpected launcher layout")
        source = source.replace(a, b)
    backup = path.with_name(path.name + ".before-studio-lock-" + str(time.time_ns()) + ".bak")
    shutil.copyfile(path, backup)
    print("Startup lock backup", backup)
    if b"\r\n" in before:
        source = source.replace("\n", "\r\n")
    try:
        path.write_bytes(source.encode("utf-8-sig" if before.startswith(b"\xef\xbb\xbf") else "utf-8"))
    except BaseException:
        path.write_bytes(before)
        raise


if __name__ == "__main__":
    install(Path(sys.argv[1]))
