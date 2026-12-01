from logging import ERROR
from flwr.simulation import run_simulation
from server import server
from client import client

backend_setup = {"init_args": {"logging_level": ERROR, "log_to_driver": False}}

run_simulation(
    server_app=server,
    client_app=client,
    num_supernodes=3, #numero de supernodes -> numero de clientes
    backend_config=backend_setup
)