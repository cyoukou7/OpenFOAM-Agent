FROM openfoam/openfoam10-paraview56:latest

RUN apt-get update && apt-get install -y python3-pip && rm -rf /var/lib/apt/lists/*

COPY . /opt/of-optimizer
RUN pip3 install -e /opt/of-optimizer

ENTRYPOINT ["of-optimizer"]
