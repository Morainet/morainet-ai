#!/usr/bin/env bash
# 手动把 docs/wiki/ 同步到 GitHub Wiki。
# 用法：bash scripts/sync_wiki.sh
# 前提：1) Wiki 已在网页创建过第一页；2) 本机已配好 GitHub 推送权限。
#
# 只新增/更新页面，不删除 wiki 上已有的其它页面。
set -euo pipefail

WIKI_URL="${WIKI_URL:-https://github.com/Morainet/morainet-ai.wiki.git}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/docs/wiki"

[ -d "$SRC" ] || { echo "找不到 $SRC" >&2; exit 1; }

# 没有 .md 时通配符会原样保留，cp 随后报一个看不懂的错；先自己检查。
shopt -s nullglob
pages=("$SRC"/*.md)
shopt -u nullglob
if [ ${#pages[@]} -eq 0 ]; then
  echo "$SRC 里没有 .md 文件" >&2
  exit 1
fi

TMP="$(mktemp -d)"
# 清理失败不能改写结果：同步成功后 rm 因占用/权限失败，退出码会变成 1，
# 调用方看到的是「失败」。这里吞掉清理错误。
trap 'rm -rf "$TMP" 2>/dev/null || true' EXIT

echo "克隆 wiki: $WIKI_URL"
git clone --quiet "$WIKI_URL" "$TMP"

cp "${pages[@]}" "$TMP"/

cd "$TMP"
git add -A
if git diff --cached --quiet; then
  echo "无变更，跳过。"
  exit 0
fi
git commit --quiet -m "docs: sync wiki from local docs/wiki"
# 显式指定 upstream：克隆一个空的 wiki 仓库时没有追踪分支，裸 `git push` 会失败。
git push --quiet -u origin HEAD
echo "已同步到 GitHub Wiki（${#pages[@]} 个页面）"
