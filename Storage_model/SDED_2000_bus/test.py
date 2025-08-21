# test_registry.py
import Pyro4
ns = Pyro4.locateNS(host="localhost", port=8081)
print("Connected to Name Server:", ns._pyroUri)
print("Current registered names:", ns.list())
