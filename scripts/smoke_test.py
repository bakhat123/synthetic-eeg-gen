from tests.check import *

if __name__ == "__main__":
    smoke(yaml.safe_load(open("configs/default.yaml")))
