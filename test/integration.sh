#!/bin/bash
# esca-aiserverd on this machine: the reference server's own smoke test,
# the golden clips scored over HTTP against the reference numbers, and L2.
#   test/integration.sh <build dir> <vqvae32.onnx> [<ESCAServerAI checkout>]
set -u
BUILD=$(cd "${1:?build dir}" && pwd)
MODEL=${2:?model}
REF=${3:-}
SRC=$(cd "$(dirname "$0")/.." && pwd)
if [ -z "${DBUS_SESSION_BUS_ADDRESS:-}" ] || [ -z "${ESCA_IN_SESSION:-}" ]; then
    ESCA_IN_SESSION=1 exec dbus-run-session -- "$0" "$@"
fi
T=$(mktemp -d)
trap 'kill $(jobs -p) 2>/dev/null; wait 2>/dev/null; rm -rf "$T"' EXIT
pass=0 fail=0
check() { if eval "$2"; then echo "PASS $1"; pass=$((pass + 1)); else echo "FAIL $1"; fail=$((fail + 1)); fi; }
curl() { env -u LD_LIBRARY_PATH curl "$@"; } # the system curl, not the test's libcurl
wait_for() { for _ in $(seq ${2:-50}); do eval "$1" && return 0; sleep 0.1; done; return 1; }
PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
mkdir -p "$T/etc/esca"
cat > "$T/etc/esca/aiserver.conf" <<J
[server]
listen = 127.0.0.1:$PORT
[models]
model = $MODEL
threshold = 0.35
[corpus]
dir = $T/corpus
J
export ESCA_CONFIG_ROOT=$T ESCA_LOG_STDERR=1
echo 0 > "$T/level"
python3 -u "$SRC/test/fake_guard.py" "$T/level" > "$T/guard.out" 2>&1 &
wait_for 'grep -q ready "$T/guard.out"'
"$BUILD/esca-aiserverd" --session > "$T/server.out" 2>&1 &
U=http://127.0.0.1:$PORT
wait_for 'curl -sf $U/v1/health >/dev/null'

check "health lists the model and the speech engines" 'curl -s $U/v1/health | python3 -c "import json,sys; h=json.load(sys.stdin); sys.exit(0 if h[\"status\"]==\"ok\" and h[\"anomaly_model\"][\"samples\"]==88200 and \"built\" in h[\"stt\"] else 1)"'
if [ -n "$REF" ]; then
    "$REF/.venv/bin/python" "$REF/tools/smoke_test.py" $U > "$T/smoke.out" 2>&1
    echo "--- reference smoke test"; grep -E "ok  |FAIL" "$T/smoke.out"
    check "the reference smoke test passes all but the speech checks this build has no engine for" '! grep FAIL "$T/smoke.out" | grep -viq "tts\|speech\|stt\|heard"'
fi
for i in 0 1 2 3 4; do
    python3 - "$SRC/test/golden/clip$i.raw" "$T/clip$i.wav" <<'PY'
import sys, wave
w = wave.open(sys.argv[2], "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(44100)
w.writeframes(open(sys.argv[1], "rb").read()); w.close()
PY
done
score() { curl -s -H "X-Sequence: $2" --data-binary @"$1" -H "Content-Type: audio/wav" $U/v1/anomaly/infer; }
check "scores over HTTP equal the reference to 1e-3 (WAV)" 'python3 - <<PY
import json, subprocess, sys
g = json.load(open("$SRC/test/golden/golden.json"))
for i in range(5):
    r = json.loads(subprocess.check_output(["curl", "-s", "-H", "Content-Type: audio/wav", "--data-binary", "@$T/clip%d.wav" % i, "$U/v1/anomaly/infer"]))
    if abs(r["score"] - g["clip%d" % i]["score"]) > 1e-3 or r["anomaly"] != (r["score"] > 0.35):
        sys.exit(1)
PY'
check "raw PCM with X-Sample-Rate, the sequence echoed" '[[ "$(curl -s -H "X-Sample-Rate: 44100" -H "X-Sequence: 77" --data-binary @"$SRC/test/golden/clip1.raw" $U/v1/anomaly/infer)" == *"\"sequence\":77"* ]]'
check "the wrong rate is refused with 400" '[ "$(curl -s -o /dev/null -w %{http_code} -H "X-Sample-Rate: 16000" --data-binary @"$SRC/test/golden/clip1.raw" $U/v1/anomaly/infer)" = 400 ]'
check "keep-alive: several requests on one connection" 'python3 - <<PY
import http.client, sys
c = http.client.HTTPConnection("127.0.0.1", $PORT)
for p in ("/v1/health", "/v1/data/stats", "/v1/anomaly/model"):
    c.request("GET", p); r = c.getresponse(); r.read()
    if r.status != 200 or r.getheader("Connection") != "keep-alive":
        sys.exit(1)
sock = c.sock
c.request("GET", "/v1/health"); c.getresponse().read()
sys.exit(0 if c.sock is sock else 1)
PY'
check "upload stores the clip and the manifest line first" '[[ "$(curl -s -F file=@$T/clip0.wav -F machine=pump-3 -F label=normal $U/v1/data/upload)" == *"pump-3/normal/"* ]] && [ "$(wc -l < $T/corpus/manifest.jsonl)" = 1 ]'
check "an unknown path is 404" '[ "$(curl -s -o /dev/null -w %{http_code} $U/v1/nothing)" = 404 ]'
check "GetHealth on D-Bus" 'busctl --user call vn.sparc.esca.AiServer1 /vn/sparc/esca/AiServer1 vn.sparc.esca.AiServer1 GetHealth | grep -q vqvae32'
echo 2 > "$T/level"
check "at L2 speech is throttled with 503" 'wait_for "grep -q speech-unloaded \"$T/server.out\"" && [ "$(curl -s -o /dev/null -w %{http_code} -H "Content-Type: application/json" -d "{\"text\": \"hi\"}" $U/v1/tts)" = 503 ] && [[ "$(curl -s -d "{\"text\":\"hi\"}" $U/v1/tts)" == *throttled* ]]'
check "at L2 anomaly scoring goes on" '[ "$(curl -s -o /dev/null -w %{http_code} -H "Content-Type: audio/wav" --data-binary @$T/clip1.wav $U/v1/anomaly/infer)" = 200 ]'

echo "$pass passed, $fail failed"
[ $fail -eq 0 ] || tail -20 "$T/server.out"
[ $fail -eq 0 ]
