#!/bin/sh
# Install the `program-profiling` shell command and bash completion.
#
# Usage:
#   ./install.sh [--prefix DIR] [--bin-dir DIR] [--uninstall]
#
# Defaults to ~/.local: command -> ~/.local/bin/program-profiling,
# completion -> ~/.local/share/bash-completion/completions/program-profiling.
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
prefix="${PREFIX:-$HOME/.local}"
bindir=""
uninstall=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --prefix)
      [ "$#" -ge 2 ] || { echo "install.sh: --prefix needs a value" >&2; exit 2; }
      prefix="$2"; shift 2 ;;
    --prefix=*)
      prefix="${1#--prefix=}"; shift ;;
    --bin-dir)
      [ "$#" -ge 2 ] || { echo "install.sh: --bin-dir needs a value" >&2; exit 2; }
      bindir="$2"; shift 2 ;;
    --bin-dir=*)
      bindir="${1#--bin-dir=}"; shift ;;
    --uninstall)
      uninstall=1; shift ;;
    -h|--help)
      sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    *)
      echo "install.sh: unknown argument: $1" >&2
      exit 2 ;;
  esac
done

[ -n "$bindir" ] || bindir="$prefix/bin"
completion_dir="$prefix/share/bash-completion/completions"
target="$bindir/program-profiling"

if [ "$uninstall" -eq 1 ]; then
  rm -f "$target" "$completion_dir/program-profiling"
  echo "removed $target"
  echo "removed $completion_dir/program-profiling"
  exit 0
fi

mkdir -p "$bindir" "$completion_dir"

# Prefer a symlink (keeps the CLI in sync with this checkout). Fall back to a
# tiny launcher that points at this checkout when symlinks are unavailable.
rm -f "$target"
if ln -s "$script_dir/bin/program-profiling" "$target" 2>/dev/null && [ -L "$target" ]; then
  :
else
  rm -f "$target"
  cat > "$target" <<EOF
#!/bin/sh
exec "$script_dir/bin/program-profiling" "\$@"
EOF
  chmod +x "$target"
fi
cp "$script_dir/completions/program-profiling.bash" "$completion_dir/program-profiling"

echo "installed command : $target"
echo "installed bash    : $completion_dir/program-profiling"
case ":$PATH:" in
  *":$bindir:"*) ;;
  *) echo "note: add $bindir to PATH:  export PATH=\"$bindir:\$PATH\"" ;;
esac
echo "verify: program-profiling doctor"
