from logging import INFO
from flwr.common.logger import log
from flwr.client import Client, ClientApp, NumPyClient
from dataset import load_data
from utils import (
    SimpleModel,
    train_model,
    evaluate_model,
    set_weights,
    get_weights,
    device
)

class FlowerClient(NumPyClient):
    def __init__(self, net, trainloader, testloader):
        super().__init__()
        self.net = net
        self.trainloader = trainloader
        self.testloader = testloader

    def fit(self, parameters, config):
        set_weights(self.net, parameters)                     #recupera parametros em tensor

        epochs = config['local_epochs']
        log(INFO, f"Epocas treindas: {epochs}")
        train_model(self.net, self.trainloader, num_epochs=epochs) 
        return get_weights(self.net), len(self.trainloader), {} #retorna os modelos em numpy arrays


    def evaluate(self, parameters, config): # -> esse método avalia o CLIENTE ( modelo local )
        set_weights(self.net, parameters)
        loss, accuracy = evaluate_model(self.net, self.testloader)
        return loss, len(self.testloader), {'accuracy': accuracy}

def client_fn(context) -> Client:
    net = SimpleModel().to(device) #modelo inicial que terá parametros substituidos pelos do modelo global
    partition_id = int(context.node_config['partition-id'])
    client_trainloader, client_testloader = load_data(partition_id)
    return FlowerClient(
        net=net,
        train_set=client_trainloader,
        test_set=client_testloader
    ).to_client()

#criando uma instância para o cliente
client = ClientApp(
    client_fn=client_fn
)