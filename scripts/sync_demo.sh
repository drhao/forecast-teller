#!/usr/bin/env bash
# 把 main 英文版（docs/en/{flu,ev,covid}）的最新預測同步到 DPH 2027 demo 分支（dph2027-demo-en，GitHub Pages 目前發布的分支）。
# 同步：data/{latest,meta,backtest}.json、report.html、method.html；資源路徑 ../../assets → ../assets，?v= 沿用 demo 原本的版本號。
# 不動 demo 自己的總覽、預測頁、回測頁、assets 與版面（demo 沒有登革熱，也不同步）。
# 用法：scripts/sync_demo.sh          # 只在暫存 worktree 準備並列出差異
#       scripts/sync_demo.sh --push   # 有差異就 commit 並 push 到 demo 分支
# 先跑完各疾病的 weekly_update.sh（中文版建完再建英文版），docs/en/ 才是最新的。
set -euo pipefail
cd "$(dirname "$0")/.."
BRANCH=dph2027-demo-en
PY=.venv/bin/python
WT=$(mktemp -d "${TMPDIR:-/tmp}/demo-sync.XXXXXX")
cleanup() { git worktree remove --force "$WT" >/dev/null 2>&1 || true; rm -rf "$WT"; }
trap cleanup EXIT

git fetch -q origin "$BRANCH"
git worktree add -q --detach "$WT" "origin/$BRANCH"

MSG=$($PY - "$WT" <<'EOF'
import json, re, shutil, sys
from pathlib import Path
src, dst = Path("docs/en"), Path(sys.argv[1]) / "docs"
origins = []
NAMES = {"flu": "流感", "ev": "腸病毒", "covid": "新冠"}
for d in ("flu", "ev", "covid"):
    assert (dst / d / "index.html").exists(), f"demo 分支沒有 docs/{d}/，結構已變，停止同步"
    for f in ("latest", "meta", "backtest"):
        shutil.copy(src / d / "data" / f"{f}.json", dst / d / "data" / f"{f}.json")
    for f in ("report", "method"):
        old = (dst / d / f"{f}.html").read_text(encoding="utf-8")
        v = re.search(r'assets/epi\.css\?v=([\w.-]+)', old)
        s = (src / d / f"{f}.html").read_text(encoding="utf-8").replace("../../assets/", "../assets/")
        if v:
            s = re.sub(r'(assets/[\w.-]+\.(?:css|js))\?v=[\w.-]+', rf'\1?v={v.group(1)}', s)
        assert "../../" not in s, f"{d}/{f}.html 還有 ../../ 路徑"
        (dst / d / f"{f}.html").write_text(s, encoding="utf-8")
    L = json.loads((src / d / "data" / "latest.json").read_text(encoding="utf-8"))
    origins.append(f"{NAMES[d]} {L['indicators'][0]['origin_yw']}")
print("、".join(origins))
EOF
)

if git -C "$WT" diff --quiet; then
  echo "demo 已是最新（$MSG），不需要同步"; exit 0
fi
git -C "$WT" diff --stat | tail -1
echo "同步內容：$MSG"
if [[ "${1:-}" == "--push" ]]; then
  git -C "$WT" add docs/flu docs/ev docs/covid
  git -C "$WT" commit -q -m "DPH 2027 Demo：同步最新預測（$MSG）

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
  git -C "$WT" push -q origin "HEAD:$BRANCH"
  echo "已推上 $BRANCH：$(git -C "$WT" log -1 --format='%h %s' | head -1)"
else
  echo "（未 push；加 --push 才會 commit 並推上 $BRANCH）"
fi
