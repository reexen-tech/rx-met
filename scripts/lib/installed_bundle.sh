#!/usr/bin/env bash
# Maintainer-side verification helper; never shipped in application bundles.
INSTALL_PREFIX="${RX_MET_INSTALL_PREFIX:-${ROOT}/.release/installed}"
rx_met_resolve_installation() {
    local variant="$1"
    local version runtime_ref
    version="$(tr -d '[:space:]' < "$ROOT/VERSION")"
    RX_MET_INSTALLED_DIR="$(realpath -e -- "$INSTALL_PREFIX/rx-met-v${version}-${variant}-linux-amd64")" || return 1
    runtime_ref="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["runtime"]["image_tag"])' "$RX_MET_INSTALLED_DIR/manifest.json")" || return 1
    RX_MET_RUNTIME_ID="$(docker image inspect --format '{{.Id}}' "$runtime_ref")" || return 1
}

# Mount only the recipe files selected on the host and pass their container paths to the example.
rx_met_example_configs() {
    local base="$1" overrides="$2" option file destination
    [[ -n "$base" ]] || { printf '必须传入 --base-config\n' >&2; return 1; }
    RX_MET_CONFIG_MOUNTS=()
    RX_MET_CONFIG_ARGS=()
    for option in --base-config --node-override-config; do
        if [[ "$option" == --base-config ]]; then
            file="$base"
            destination=/config/base_config.json
        else
            [[ -n "$overrides" ]] || continue
            file="$overrides"
            destination=/config/node_override_config.json
        fi
        if [[ ! -f "$file" || ! -r "$file" ]]; then
            printf '%s 配置文件不存在或不可读: %s\n' "$option" "$file" >&2
            return 1
        fi
        file="$(realpath -e -- "$file")" || return 1
        RX_MET_CONFIG_MOUNTS+=(-v "$file:$destination:ro" --group-add "$(stat -c '%g' "$file")")
        RX_MET_CONFIG_ARGS+=("$option" "$destination")
    done
}
