# Build:  docker build -t rootpurge-notebook .
# Run:    docker run -d --rm --name jupyter-server -p 8888:8888 -v "${PWD}":/home/jovyan/work rootpurge-notebook
FROM quay.io/jupyter/base-notebook

RUN pip install --no-cache-dir uv

COPY setup.sh requirements.txt /tmp/
RUN bash /tmp/setup.sh && conda clean -afy
