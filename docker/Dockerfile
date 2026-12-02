# Simulator image for the active-exploration runs: the BEHAVIOR-1K release image plus the
# OpenAI client the actor uses to reach the model server. Build from the repository root:
#
#   docker build -f docker/Dockerfile -t esi-active .
#
# Contents of the base image:
#   conda envs : base (Python 3.13) and behavior (Python 3.11, used by OmniGibson)
#   OmniGibson 3.9.1, Isaac Sim 5.1, torch, numpy, scipy, opencv, Pillow, PyYAML, httpx, pytest
#   /entrypoint.sh activates the behavior env before running the command
FROM stanfordvl/behavior:3.9.1@sha256:b789b8d8efefda509b37404a676523d6cee81e2860558287cf6c34c2af3b79c7

# The default PATH points at the base env, where OmniGibson is not installed. Always install
# with the behavior env's pip.
ARG PIP=/opt/conda/envs/behavior/bin/pip
COPY requirements.txt /tmp/requirements.txt
RUN $PIP install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

# `docker exec` bypasses the entrypoint; activate the behavior env for interactive and login
# shells as well.
RUN printf '%s\n' \
      'source /opt/conda/etc/profile.d/conda.sh' \
      'conda activate behavior' \
      > /etc/profile.d/10-behavior-env.sh \
 && printf '%s\n' \
      'source /opt/conda/etc/profile.d/conda.sh' \
      'conda activate behavior' \
      >> /root/.bashrc

# Accept the Omniverse EULA non-interactively and render without a display.
ENV OMNI_KIT_ACCEPT_EULA=YES \
    ACCEPT_EULA=Y \
    PRIVACY_CONSENT=Y \
    OMNIGIBSON_HEADLESS=1

# The base image's ENTRYPOINT (/entrypoint.sh) is kept so commands run in the behavior env.
