"""Sequential local transport for Flower's Server and wrapped NumPyClients."""

from flwr.common import DisconnectRes, serde
from flwr.server import Server, SimpleClientManager
from flwr.server.client_proxy import ClientProxy


def wire_copy(message, encode, decode):
    proto = encode(message)
    return decode(type(proto).FromString(proto.SerializeToString()))


class InProcessProxy(ClientProxy):
    def __init__(self, client_id, make_client):
        super().__init__(str(client_id))
        self.client_id = client_id
        self.make_client = make_client

    def get_properties(self, ins, timeout, group_id):
        return self.make_client(self.client_id).to_client().get_properties(ins)

    def get_parameters(self, ins, timeout, group_id):
        response = self.make_client(self.client_id).to_client().get_parameters(ins)
        return wire_copy(response, serde.get_parameters_res_to_proto, serde.get_parameters_res_from_proto)

    def fit(self, ins, timeout, group_id):
        request = wire_copy(ins, serde.fit_ins_to_proto, serde.fit_ins_from_proto)
        response = self.make_client(self.client_id).to_client().fit(request)
        return wire_copy(response, serde.fit_res_to_proto, serde.fit_res_from_proto)

    def evaluate(self, ins, timeout, group_id):
        request = wire_copy(ins, serde.evaluate_ins_to_proto, serde.evaluate_ins_from_proto)
        response = self.make_client(self.client_id).to_client().evaluate(request)
        return wire_copy(response, serde.evaluate_res_to_proto, serde.evaluate_res_from_proto)

    def reconnect(self, ins, timeout, group_id):
        return DisconnectRes(reason="ACK")


class ContinuingServer(Server):
    """Flower starts each fit() at one. Dispatch with the saved global round offset."""

    def __init__(self, *, completed_rounds, **kwargs):
        super().__init__(**kwargs)
        self.completed_rounds = completed_rounds

    def fit_round(self, server_round, timeout):
        return super().fit_round(self.completed_rounds + server_round, timeout)

    def evaluate_round(self, server_round, timeout):
        return super().evaluate_round(self.completed_rounds + server_round, timeout)


def run_server(strategy, make_client, num_clients, rounds, *, completed_rounds=0):
    manager = SimpleClientManager()
    for client_id in range(num_clients):
        manager.register(InProcessProxy(client_id, make_client))
    server = ContinuingServer(completed_rounds=completed_rounds, client_manager=manager, strategy=strategy)
    server.set_max_workers(1)
    return server.fit(num_rounds=rounds, timeout=None)
