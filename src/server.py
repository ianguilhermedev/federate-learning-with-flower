from flwr.common import ndarrays_to_parameters
from flwr.server import ServerConfig, ServerApp, ServerAppComponents
from flwr.server.strategy import FedAvg
from utils import (
    SimpleModel,
    get_weights,
    device
)


def fit_config(server_round):
    config_dict = {
        'local_epochs' : 2 if server_round < 3 else 5
    }
    return config_dict

net = SimpleModel().to(device)
params = ndarrays_to_parameters(get_weights(net))#parametros iniciais

#TODO: adicionar DP
def server_fn(context):

    strategy = FedAvg(
        min_fit_clients=3,        #fração de treino
        fraction_evaluate=0.0,   #fração de avaliação
        #evaluate_fn=evaluate,    #método de avaliação do modelo global
        initial_parameters=params,
        on_evaluate_config_fn=fit_config,
    )
    config = ServerConfig(
        num_rounds=3
    )

    return ServerAppComponents(
        strategy=strategy,
        config=config
    )

server = ServerApp(
    server_fn=server_fn
)