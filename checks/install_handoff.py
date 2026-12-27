"""Make a launcher-owned private model restartable without restarting Docker."""

from pathlib import Path
import sys, time, shutil

# Keep the existing --rm container, auth configuration in tmpfs and loopback port.
# Bash job control puts the model and its workers in a separate process group.
SUPERVISOR = """set -eu -m
for i in {1..300}; do
  if test -s /dev/shm/local.ini; then break; fi
  sleep 0.1
done
test -s /dev/shm/local.ini
trap 'exit 0' TERM INT
while true; do
  while test -e /dev/shm/studio.pause; do touch /dev/shm/studio.stopped; sleep 0.3; done
  if test -e /dev/shm/studio.stopped; then unlink /dev/shm/studio.stopped; fi
  /opt/ninfer/entrypoint.sh serve "$@" --config /dev/shm/local.ini &
  worker=$!
  while kill -0 $worker 2>/dev/null; do
    if test -e /dev/shm/studio.pause; then
      kill -TERM -- -$worker 2>/dev/null || true
      for j in {1..120}; do kill -0 -- -$worker 2>/dev/null || break; sleep 0.2; done
      kill -KILL -- -$worker 2>/dev/null || true
      wait $worker 2>/dev/null || true
      break
    fi
    sleep 0.3
  done
  if ! test -e /dev/shm/studio.pause; then wait $worker || exit 1; exit 1; fi
done"""


def install(path):
    source = path.read_bytes()
    text = source.decode("utf-8-sig")
    if "local.ninfer.handoff=1" in text:
        return
    old = next(l for l in text.splitlines() if l.startswith("    $waitForConfig = "))
    # The existing launcher only passes fixed space-free command arguments.
    shell = SUPERVISOR.replace('"$@"', "$@").replace("'", "''")
    changes = [
        (
            old,
            "    $waitForConfig = @'\n"
            + shell
            + "\n'@\n    $waitForConfig = $waitForConfig.Replace([string][char]13, '')",
        ),
        (
            "'--name',$privateName,'--label',$label,",
            "'--name',$privateName,'--label',$label,'--label','local.ninfer.handoff=1',",
        ),
        ("if (-not $owned -and $McpConfig -eq $usualMcp)", "if ($McpConfig -eq $usualMcp)"),
        ("# The shared model may be offline", "# A shared or supervised private model may be offline"),
    ]
    for a, b in changes:
        if text.count(a) != 1:
            raise ValueError("Unexpected launcher version")
        text = text.replace(a, b)
    backup = path.with_suffix(".ps1.before-video-" + str(time.time_ns()) + ".bak")
    shutil.copyfile(path, backup)
    print("Backup", backup)
    try:
        path.write_bytes(text.encode("utf-8-sig" if source.startswith(b"\xef\xbb\xbf") else "utf-8"))
    except BaseException:
        path.write_bytes(source)
        raise


if __name__ == "__main__":
    install(Path(sys.argv[1]))
