#!/usr/bin/env bash
# wip-source-checkout.sh REPO REV DEST: a detached worktree of REV with only the
# submodules a WIP build reads (sparkinfer, xgrammar with its nested 3rdparty,
# transformers), each at the commit REV pins. Submodules clone from REPO's own
# module object stores when they hold the pinned commit (no network, ~1 s each),
# keep their real origin URL, and are verified against their tree locks; a
# missing commit falls back to the network. Publishing-only submodules
# (gptqmodel, tool-eval-bench) are left uninitialized.
set -euo pipefail

[[ $# -eq 3 ]] || { echo "usage: wip-source-checkout.sh REPO REV DEST" >&2; exit 2; }
repo="$(git -C "$1" rev-parse --show-toplevel)"
rev="$2"
dest="$3"
common="$(git -C "$repo" rev-parse --path-format=absolute --git-common-dir)"

git -C "$repo" worktree add --detach "$dest" "$rev" >/dev/null

# resolve_url REPO URL: URL as `git submodule init` would record it for REPO. A
# ./ or ../ URL is taken relative to REPO's default remote (the current branch's
# remote, else origin; REPO's own path when it has none), as git's relative_url()
# does; any other URL comes back unchanged.
resolve_url() {
  local repo="$1" url="$2" branch remote base sep=/ relative=0
  if [ -z "$url" ]; then
    echo "resolve_url: empty submodule URL in $repo" >&2
    return 1
  fi
  case "$url" in ./* | ../*) ;; *) printf '%s\n' "$url"; return 0 ;; esac
  branch="$(git -C "$repo" symbolic-ref -q --short HEAD || true)"
  remote=origin
  if [ -n "$branch" ]; then
    remote="$(git -C "$repo" config "branch.$branch.remote" || echo origin)"
  fi
  base="$(git -C "$repo" config "remote.$remote.url" || git -C "$repo" rev-parse --show-toplevel)" || base=
  base="${base%/}"
  if [ -z "$base" ]; then
    echo "resolve_url: no remote URL or top level in $repo to resolve '$url' against" >&2
    return 1
  fi
  # Git's url_is_local_not_ssh: no ':' before the first '/' (scp-style host:path
  # and scheme://host URLs are remote); a local path not starting with '/' is relative.
  case "${base%%/*}" in
    *:*) ;;
    *) case "$base" in /*) ;; ./* | ../*) relative=1 ;; *) relative=1; base="./$base" ;; esac ;;
  esac
  while :; do
    case "$url" in
      ../*)
        url="${url#../}"
        if [[ "$base" == */* ]]; then base="${base%/*}"
        elif [[ "$base" == *:* ]]; then base="${base%:*}"; sep=:
        elif [ "$relative" -eq 0 ] && [ "$base" != . ]; then base=.
        else echo "cannot strip one component off url '$base'" >&2; return 1
        fi ;;
      ./*) url="${url#./}" ;;
      *) break ;;
    esac
  done
  url="$base$sep${url%/}"
  # A relative remote is relative to REPO's top level, not to the caller's cwd.
  if [ "$relative" -eq 1 ]; then
    local top
    top="$(git -C "$repo" rev-parse --show-toplevel)" || return 1
    url="$(cd "$top" && realpath -m -- "$url")" || return 1
  fi
  printf '%s\n' "$url"
}

# gitmodules_entries REPO KEY: set entry_names and entry_values to the name and
# KEY (path or url) of every submodule in REPO's .gitmodules. No .gitmodules, or
# none with KEY, is an empty list; a .gitmodules that cannot be read or parsed
# fails. The enumeration's status is checked here, never lost in a process
# substitution (review #2488): wait collects it. git config -z ends each entry
# with NUL and puts a newline between key and value, so a value holding an
# escaped newline, or a name holding a space, stays one entry (review #2489).
# Callers declare both arrays local.
gitmodules_entries() {
  local repo="$1" key="$2" file="$1/.gitmodules" status=0 record name value
  entry_names=()
  entry_values=()
  if [ ! -e "$file" ] && [ ! -L "$file" ]; then
    return 0
  fi
  if [ ! -f "$file" ] || [ ! -r "$file" ]; then
    echo "$file is not a readable file" >&2
    return 1
  fi
  while IFS= read -r -d '' record; do
    name="${record%%$'\n'*}"
    value=
    [[ "$record" != *$'\n'* ]] || value="${record#*$'\n'}"
    name="${name#submodule.}"
    entry_names+=("${name%."$key"}")
    entry_values+=("$value")
  done < <(git -C "$repo" config -z -f .gitmodules --get-regexp "^submodule\\..*\\.$key\$")
  wait "$!" || status=$?
  # Exit 1 is "no matching key"; anything else (128 for a parse error) is a failure.
  case "$status" in
    0) ;;
    1) entry_names=(); entry_values=(); return 0 ;;
    *) entry_names=(); entry_values=()
       echo "cannot read $file (git config exit $status)" >&2; return 1 ;;
  esac
}

# submodule_from_local SUPER PATH MODULES_DIR: initialize PATH inside SUPER from
# MODULES_DIR/PATH when that store holds the pinned commit, else from its URL.
# The upstream URL comes from SUPER's own .gitmodules and goes on the command
# line; the recorded submodule.<name>.url is neither read nor written: worktrees
# share one .git/config, so another worktree may pin a different URL there (#659
# job 12795 read a concurrent mirror path and failed the lock's repository
# check). No `submodule init` either, since it would record the URL; the
# submodule.<name>.active flag it would set (needed by `git submodule status`,
# which wip-cards checks) is recorded only when missing and names no URL.
submodule_from_local() {
  local super="$1" path="$2" modules="$3" pinned name raw url reference i
  local -a entry_names entry_values
  pinned="$(git -C "$super" ls-tree HEAD -- "$path" | awk '$2 == "commit" {print $3}')"
  [[ -n "$pinned" ]] || { echo "$path is not a submodule of $super" >&2; return 2; }
  gitmodules_entries "$super" path || return 2
  name=
  for i in ${entry_names[@]+"${!entry_names[@]}"}; do
    if [[ "${entry_values[i]}" == "$path" ]]; then name="${entry_names[i]}"; break; fi
  done
  [[ -n "$name" ]] || { echo "$path has no .gitmodules entry in $super" >&2; return 2; }
  # Separate steps: a lookup inside the argument of another substitution would
  # hide its failure, and an empty URL must stop the checkout.
  raw="$(git -C "$super" config -f .gitmodules --get "submodule.$name.url")" || raw=
  [[ -n "$raw" ]] || { echo "$super: submodule $name has no url in .gitmodules" >&2; return 2; }
  url="$(resolve_url "$super" "$raw")" || { echo "$super: cannot resolve the url of submodule $name" >&2; return 2; }
  reference="$modules/$path"
  if [[ -d "$reference" ]] && git -C "$reference" cat-file -e "$pinned^{commit}" 2>/dev/null; then
    git -C "$super" -c protocol.file.allow=always -c "submodule.$name.url=$reference" \
      submodule update -q --reference "$reference" -- "$path" || return 2
  elif [[ -d "$reference" ]]; then
    git -C "$super" -c "submodule.$name.url=$url" submodule update -q --reference "$reference" -- "$path" || return 2
  else
    git -C "$super" -c "submodule.$name.url=$url" submodule update -q -- "$path" || return 2
  fi
  git -C "$super/$path" remote set-url origin "$url" || return 2
  if [[ "$(git -C "$super" config --type=bool "submodule.$name.active" 2>/dev/null)" != true ]]; then
    git -C "$super" config "submodule.$name.active" true || return 2
  fi
}

submodule_from_local "$dest" third_party/sparkinfer "$common/modules"
submodule_from_local "$dest" third_party/transformers "$common/modules"
submodule_from_local "$dest" third_party/xgrammar "$common/modules"
xgrammar_modules="$common/modules/third_party/xgrammar/modules"
declare -a entry_names entry_values
gitmodules_entries "$dest/third_party/xgrammar" path
nested_paths=(${entry_values[@]+"${entry_values[@]}"})
for nested in ${nested_paths[@]+"${nested_paths[@]}"}; do
  submodule_from_local "$dest/third_party/xgrammar" "$nested" "$xgrammar_modules"
done

for name in sparkinfer xgrammar transformers; do
  python3 "$dest/scripts/build/verify-$name-source.py" \
    --source "$dest/third_party/$name" --lock "$dest/third_party/$name.lock.json" >/dev/null
done
echo "WIP source checkout: $(git -C "$dest" rev-parse HEAD) at $dest"
