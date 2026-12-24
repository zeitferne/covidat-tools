# Keep the Python version in step with requirements*.txt (compiled for it) and
# .github/workflows/update-data.yaml.
FROM mcr.microsoft.com/devcontainers/python:3.14

ARG USERNAME=vscode

ENV DEVCONTAINER=true

# Silences debconf's frontend warnings; ARG keeps it out of the runtime env.
ARG DEBIAN_FRONTEND=noninteractive

# All notebooks call setlocale(LC_ALL, "de_AT.UTF-8"), which fails unless the
# locale was generated. It is not made the default: the update workflow doesn't
# do that either.
RUN apt-get update \
  && apt-get install -y --no-install-recommends locales \
  && sed -i 's/^# *\(de_AT\.UTF-8 UTF-8\)/\1/' /etc/locale.gen \
  && locale-gen \
  && locale -a | grep -qi '^de_AT\.utf-\?8$' \
  && rm -rf /var/lib/apt/lists/*

# devcontainer.json's volume mount points: a fresh named volume copies the
# image's content there, so this makes them owned by $USERNAME, not root.
RUN mkdir -p \
    /commandhistory \
    /workspaces/covidat-tools/.venv \
    /home/$USERNAME/.cache/uv \
    /home/$USERNAME/.claude \
  && touch /commandhistory/.bash_history \
  && chown -R $USERNAME:$USERNAME \
    /commandhistory \
    /workspaces \
    /home/$USERNAME/.cache \
    /home/$USERNAME/.claude

# Persist bash history to the /commandhistory volume after every command.
RUN printf '%s\n' \
    'export HISTFILE=/commandhistory/.bash_history' \
    'export PROMPT_COMMAND="${PROMPT_COMMAND:+$PROMPT_COMMAND; }history -a"' \
    >> /home/$USERNAME/.bashrc

WORKDIR /workspaces/covidat-tools

USER $USERNAME

ENV PATH="/home/$USERNAME/.local/bin:${PATH}"

# Use the base image's Python rather than a uv-managed copy.
ENV UV_PYTHON_PREFERENCE=only-system

# pipefail per RUN, since Podman/Buildah ignore SHELL (OCI image format).
RUN set -o pipefail && curl -fsSL https://astral.sh/uv/install.sh | sh

# Same version constraint as in .github/workflows/update-data.yaml. With pip,
# because hatch uses it to install its plugins (hatch-pip-compile). No cache:
# at run time, a volume is mounted over it anyway.
RUN uv tool install --no-cache --with pip 'hatch~=1.16.5'

# Native install: standalone binary, not npm.
RUN set -o pipefail && curl -fsSL https://claude.ai/install.sh | bash
