# Build:  docker build -t rootpurge-notebook .
# Run:    docker run -d --rm --name jupyter-server -p 8888:8888 -v "${PWD}":/home/jovyan/work rootpurge-notebook
FROM quay.io/jupyter/base-notebook

COPY setup.sh /tmp/setup.sh
RUN bash /tmp/setup.sh && conda clean -afy
