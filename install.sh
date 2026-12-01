#!/bin/sh
set -eu
export LC_ALL=C

usage() {
    cat <<'HELP'
Usage: sh install.sh [--version TAG] [--install-dir DIR]

Install TurnQ for the current user on Linux or macOS.
  --version TAG      Use this release tag, including the leading v.
                     Default: the latest stable release.
  --install-dir DIR  Destination directory. Default: $HOME/.local/bin.
  -h, --help         Show this help.
HELP
}

fail() {
    printf 'turnq installer: %s\n' "$*" >&2
    exit 1
}

version=
install_dir=
while [ "$#" -gt 0 ]; do
    case "$1" in
        --version)
            [ "$#" -ge 2 ] && [ -n "$2" ] || fail '--version requires a release tag'
            version=$2
            shift 2
            ;;
        --install-dir)
            [ "$#" -ge 2 ] && [ -n "$2" ] || fail '--install-dir requires a directory'
            install_dir=$2
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *) fail "unknown option '$1'. Run with --help for usage." ;;
    esac
done

number='(0|[1-9][0-9]*)'
identifier="($number|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
core="v$number\.$number\.$number"
prerelease="(-$identifier(\.$identifier)*)?"
build='(\+[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?'

valid_tag() {
    case "$1" in
        *[!A-Za-z0-9.+-]*) return 1 ;;
    esac
    printf '%s\n' "$1" | grep -Exq "$2"
}

if [ -n "$version" ] && ! valid_tag "$version" "$core$prerelease$build"; then
    fail "invalid release tag '$version'. Use a tag such as v0.1.0-alpha.1."
fi

os=$(uname -s) || fail 'could not determine the operating system'
arch=$(uname -m) || fail 'could not determine the CPU architecture'
case "$arch" in
    x86_64|amd64) cpu=x86_64 ;;
    aarch64|arm64) cpu=aarch64 ;;
    *) fail "unsupported host: $os $arch" ;;
esac
case "$os" in
    Linux) target=$cpu-unknown-linux-gnu ;;
    Darwin) target=$cpu-apple-darwin ;;
    *) fail "unsupported host: $os $arch" ;;
esac

command -v curl >/dev/null 2>&1 || fail 'curl is required'
if command -v sha256sum >/dev/null 2>&1; then
    hash_command=sha256sum
elif command -v shasum >/dev/null 2>&1; then
    hash_command=shasum
else
    fail 'sha256sum or shasum is required'
fi

fetch() {
    curl -q --globoff --proto '=https' --proto-redir '=https' --tlsv1.2 \
        --location --max-redirs 10 --fail --silent --show-error --retry 2 \
        --connect-timeout 15 "$@"
}

releases=https://github.com/MoxxyLabs/TurnQ/releases
if [ -z "$version" ]; then
    no_stable='could not find a stable TurnQ release. To use a prerelease, pass --version TAG.'
    release_url=$(fetch --output /dev/null --write-out '%{url_effective}' "$releases/latest") \
        || fail "$no_stable"
    case "$release_url" in
        "$releases/tag/"*)
            version=$(printf '%s' "${release_url#"$releases/tag/"}" | sed 's/%2[Bb]/+/g')
            ;;
        *) fail "$no_stable" ;;
    esac
    valid_tag "$version" "$core$build" || fail "$no_stable"
fi

if [ -z "$install_dir" ]; then
    [ -n "${HOME:-}" ] || fail 'set HOME or pass --install-dir DIR'
    install_dir=$HOME/.local/bin
fi
case "$install_dir" in
    /*) ;;
    *) install_dir=$(pwd -P)/$install_dir ;;
esac

asset=turnq-$version-$target.tar.gz
asset_root=$releases/download/$version
mkdir -p "$install_dir" || fail "could not create '$install_dir'"
stage=
cleanup() {
    if [ -n "$stage" ]; then
        rm -rf "${stage:?}"
    fi
}
trap cleanup 0
trap 'exit 1' HUP INT TERM
stage=$(mktemp -d "$install_dir/.turnq-install.XXXXXXXX") || fail 'could not create a temporary directory'

fetch --output "$stage/SHA256SUMS" "$asset_root/SHA256SUMS" \
    || fail "could not download SHA256SUMS for $version"
expected=$(awk -v asset="$asset" '
    { sub(/\r$/, "") }
    $2 == asset {
        matches++
        if (length($0) == 66 + length(asset) && substr($0, 65, 2) == "  " &&
            length($1) == 64 && $1 ~ /^[0-9a-fA-F]+$/) digest = tolower($1)
    }
    END {
        if (matches != 1 || digest == "") exit 1
        print digest
    }
' "$stage/SHA256SUMS") || fail "SHA256SUMS must contain exactly one valid SHA-256 entry for $asset"

archive=$stage/$asset
fetch --output "$archive" "$asset_root/$asset" || fail "could not download $asset"
# Hash via standard input so spaces or backslashes in the install path cannot change the output format.
if [ "$hash_command" = sha256sum ]; then
    actual=$(sha256sum < "$archive") || fail "could not hash $asset"
else
    actual=$(shasum -a 256 < "$archive") || fail "could not hash $asset"
fi
[ "${actual%% *}" = "$expected" ] || fail "SHA-256 mismatch for $asset"

# Extract only the expected regular file to standard output.
unset TAR_OPTIONS
tar -tzf "$archive" > "$stage/archive-entries" || fail "could not read $asset"
printf '%s\n' turnq | cmp -s "$stage/archive-entries" - \
    || fail "$asset must contain exactly one file named turnq"
entry=$(tar -tvzf "$archive") || fail "could not inspect $asset"
case "$entry" in
    -*) ;;
    *) fail "$asset must contain a regular file named turnq" ;;
esac
candidate=$stage/turnq
tar -xOzf "$archive" -- turnq > "$candidate" || fail "could not extract $asset"
[ -s "$candidate" ] || fail "$asset contains an empty turnq file"
chmod 0755 "$candidate" || fail 'could not make turnq executable'
[ ! -d "$install_dir/turnq" ] || fail "'$install_dir/turnq' is a directory"
mv -f "$candidate" "$install_dir/" || fail "could not install turnq in '$install_dir'"
printf 'Installed TurnQ %s to %s/turnq\n' "$version" "$install_dir"
