TABLE1 = [



{"dataset":"MNIST","network":"fcn9x200","training":"standard","activation":"relu","layers":9,"eps":"0.005","our": None,"baseline":None},
{"dataset":"MNIST","network":"fcn4x1024","training":"standard","activation":"relu","layers":4,"eps":"0.005","our":None,"baseline":None},
{"dataset":"MNIST","network":"fcn6x500","training":"standard","activation":"relu","layers":6,"eps":"0.005","our":None,"baseline":None},
{"dataset":"MNIST","network":"fcn6x500","training":"pgd","activation":"relu","layers":6,"eps":"0.005","our":None,"baseline":None},
{"dataset":"MNIST","network":"conv","training":"diffai","activation":"relu","layers":3,"eps":"0.005","our":None,"baseline":None},
{"dataset":"MNIST","network":"conv","training":"pgd","activation":"relu","layers":3,"eps":"0.005","our":None,"baseline":None},
{"dataset":"MNIST","network":"conv","training":"standard","activation":"relu","layers":6,"eps":"0.005","our":None,"baseline":None},

# ReLU6
{"dataset":"MNIST","network":"conv","training":"standard","activation":"relu6","layers":3,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn3x50","training":"standard","activation":"relu6","layers":3,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn3x100","training":"standard","activation":"relu6","layers":3,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn4x1024","training":"standard","activation":"relu6","layers":4,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn5x100","training":"diffai","activation":"relu6","layers":5,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn6x100","training":"standard","activation":"relu6","layers":6,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn6x200","training":"standard","activation":"relu6","layers":6,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn6x500","training":"pgd","activation":"relu6","layers":6,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn6x500","training":"standard","activation":"relu6","layers":6,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn9x100","training":"standard","activation":"relu6","layers":9,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn9x200","training":"standard","activation":"relu6","layers":9,"eps":"0.005","our":None,"baseline":"\\xmark"},

# HardTanh
{"dataset":"MNIST","network":"fcn3x50","training":"standard","activation":"hardtanh","layers":3,"eps":"0.005","our":None,"baseline":None},
{"dataset":"MNIST","network":"fcn3x100","training":"standard","activation":"hardtanh","layers":3,"eps":"0.005","our":None,"baseline":None},
{"dataset":"MNIST","network":"fcn5x100","training":"diffai","activation":"hardtanh","layers":5,"eps":"0.005","our":None,"baseline":None},
{"dataset":"MNIST","network":"fcn6x500","training":"pgd","activation":"hardtanh","layers":6,"eps":"0.005","our":None,"baseline":None},

# HardSigmoid
{"dataset":"MNIST","network":"fcn3x50","training":"standard","activation":"hardsigmoid","layers":3,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn3x100","training":"standard","activation":"hardsigmoid","layers":3,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn5x100","training":"diffai","activation":"hardsigmoid","layers":5,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn6x500","training":"pgd","activation":"hardsigmoid","layers":6,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn9x100","training":"standard","activation":"hardsigmoid","layers":9,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn9x200","training":"standard","activation":"hardsigmoid","layers":9,"eps":"0.005","our":None,"baseline":"\\xmark"},

# HardSwish
{"dataset":"MNIST","network":"fcn3x50","training":"standard","activation":"hardswish","layers":3,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn3x100","training":"standard","activation":"hardswish","layers":3,"eps":"0.005","our":None,"baseline":"\\xmark"},

# GELU
{"dataset":"MNIST","network":"fcn3x50","training":"standard","activation":"gelu","layers":3,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn3x100","training":"standard","activation":"gelu","layers":3,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn4x1024","training":"standard","activation":"gelu","layers":4,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn5x100","training":"diffai","activation":"gelu","layers":5,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn6x100","training":"standard","activation":"gelu","layers":6,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn6x200","training":"standard","activation":"gelu","layers":6,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn6x500","training":"pgd","activation":"gelu","layers":6,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn6x500","training":"standard","activation":"gelu","layers":6,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn9x100","training":"standard","activation":"gelu","layers":9,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn9x200","training":"standard","activation":"gelu","layers":9,"eps":"0.005","our":None,"baseline":"\\xmark"},

# ELU
{"dataset":"MNIST","network":"fcn3x100","training":"standard","activation":"elu","layers":3,"eps":"0.005","our":None,"baseline":"\\xmark"},



{"dataset":"CIFAR10","network":"fcn4x100","training":"standard","activation":"relu","layers":4,"eps":"8/255","our":None,"baseline":None},
{"dataset":"CIFAR10","network":"fcn6x100","training":"standard","activation":"relu","layers":6,"eps":"8/255","our":None,"baseline":None},
{"dataset":"CIFAR10","network":"fcn9x200","training":"standard","activation":"relu","layers":9,"eps":"8/255","our":None,"baseline":None},
{"dataset":"CIFAR10","network":"fcn7x1024","training":"standard","activation":"relu","layers":7,"eps":"8/255","our":None,"baseline":None},
{"dataset":"CIFAR10","network":"conv","training":"diffai","activation":"relu","layers":3,"eps":"8/255","our":None,"baseline":None},
{"dataset":"CIFAR10","network":"conv","training":"pgd","activation":"relu","layers":3,"eps":"8/255","our":None,"baseline":None},
{"dataset":"CIFAR10","network":"conv","training":"standard","activation":"relu","layers":3,"eps":"8/255","our":None,"baseline":None},
{"dataset":"CIFAR10","network":"conv","training":"standard","activation":"relu","layers":6,"eps":"8/255","our":None,"baseline":None},
{"dataset":"CIFAR10","network":"conv","training":"pgd","activation":"relu","layers":6,"eps":"8/255","our":None,"baseline":None},
{"dataset":"CIFAR10","network":"fcn6x500","training":"standard","activation":"relu","layers":6,"eps":"8/255","our":None,"baseline":None},
{"dataset":"CIFAR10","network":"fcn6x500","training":"pgd","activation":"relu","layers":6,"eps":"8/255","our":None,"baseline":None},

# ReLU6
{"dataset":"CIFAR10","network":"fcn4x100","training":"standard","activation":"relu6","layers":4,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn6x100","training":"standard","activation":"relu6","layers":6,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn6x500","training":"pgd","activation":"relu6","layers":6,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn6x500","training":"standard","activation":"relu6","layers":6,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn7x1024","training":"standard","activation":"relu6","layers":7,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn9x200","training":"standard","activation":"relu6","layers":9,"eps":"8/255","our":None,"baseline":"\\xmark"},

# HardTanh
{"dataset":"CIFAR10","network":"fcn4x100","training":"standard","activation":"hardtanh","layers":4,"eps":"8/255","our":None,"baseline":None},
{"dataset":"CIFAR10","network":"fcn6x100","training":"standard","activation":"hardtanh","layers":6,"eps":"8/255","our":None,"baseline":None},
{"dataset":"CIFAR10","network":"fcn6x500","training":"pgd","activation":"hardtanh","layers":6,"eps":"8/255","our":None,"baseline":None},
{"dataset":"CIFAR10","network":"fcn6x500","training":"standard","activation":"hardtanh","layers":6,"eps":"8/255","our":None,"baseline":None},
{"dataset":"CIFAR10","network":"fcn7x1024","training":"standard","activation":"hardtanh","layers":7,"eps":"8/255","our":None,"baseline":None},
{"dataset":"CIFAR10","network":"fcn9x200","training":"standard","activation":"hardtanh","layers":9,"eps":"8/255","our":None,"baseline":None},

# HardSwish
{"dataset":"CIFAR10","network":"fcn4x100","training":"standard","activation":"hardswish","layers":4,"eps":"8/255","our":None,"baseline":"\\xmark"},

# HardSigmoid
{"dataset":"CIFAR10","network":"fcn4x100","training":"standard","activation":"hardsigmoid","layers":4,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn6x500","training":"pgd","activation":"hardsigmoid","layers":6,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn6x500","training":"standard","activation":"hardsigmoid","layers":6,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn7x1024","training":"standard","activation":"hardsigmoid","layers":7,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn9x200","training":"standard","activation":"hardsigmoid","layers":9,"eps":"8/255","our":None,"baseline":"\\xmark"},

# GELU
{"dataset":"CIFAR10","network":"fcn4x100","training":"standard","activation":"gelu","layers":4,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn6x100","training":"standard","activation":"gelu","layers":6,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn6x500","training":"pgd","activation":"gelu","layers":6,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn6x500","training":"standard","activation":"gelu","layers":6,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn7x1024","training":"standard","activation":"gelu","layers":7,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn9x200","training":"standard","activation":"gelu","layers":9,"eps":"8/255","our":None,"baseline":"\\xmark"},

]


TABLE2 =[

{"dataset":"MNIST","network":"fcn3x50","training":"standard","activation":"relu","layers":3,"eps":"0.005","our":None,"baseline":None},
{"dataset":"MNIST","network":"fcn3x100","training":"standard","activation":"relu","layers":3,"eps":"0.005","our":None,"baseline":None},

{"dataset":"MNIST","network":"conv","training":"standard","activation":"relu","layers":3,"eps":"0.005","our":None,"baseline":None},
{"dataset":"MNIST","network":"conv","training":"diffai","activation":"relu","layers":3,"eps":"0.005","our":None,"baseline":None},
{"dataset":"MNIST","network":"conv","training":"pgd","activation":"relu","layers":3,"eps":"0.005","our":None,"baseline":None},
{"dataset":"MNIST","network":"conv","training":"standard","activation":"relu","layers":6,"eps":"0.005","our":None,"baseline":None},

# HardSigmoid
{"dataset":"MNIST","network":"fcn3x50","training":"standard","activation":"hardsigmoid","layers":3,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn3x100","training":"standard","activation":"hardsigmoid","layers":3,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn6x100","training":"standard","activation":"hardsigmoid","layers":6,"eps":"0.005","our":None,"baseline":"\\xmark"},
{"dataset":"MNIST","network":"fcn6x200","training":"standard","activation":"hardsigmoid","layers":6,"eps":"0.005","our":None,"baseline":"\\xmark"},



{"dataset":"CIFAR10","network":"conv","training":"diffai","activation":"relu","layers":3,"eps":"8/255","our":None,"baseline":None},
{"dataset":"CIFAR10","network":"conv","training":"pgd","activation":"relu","layers":3,"eps":"8/255","our":None,"baseline":None},

# ReLU6
{"dataset":"CIFAR10","network":"fcn6x500","training":"pgd","activation":"relu6","layers":6,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn6x500","training":"standard","activation":"relu6","layers":6,"eps":"8/255","our":None,"baseline":"\\xmark"},

# HardSigmoid
{"dataset":"CIFAR10","network":"fcn4x100","training":"standard","activation":"hardsigmoid","layers":4,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn6x500","training":"pgd","activation":"hardsigmoid","layers":6,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn7x1024","training":"standard","activation":"hardsigmoid","layers":7,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn9x200","training":"standard","activation":"hardsigmoid","layers":9,"eps":"8/255","our":None,"baseline":"\\xmark"},

# HardTanh
{"dataset":"CIFAR10","network":"fcn4x100","training":"standard","activation":"hardtanh","layers":4,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn6x500","training":"pgd","activation":"hardtanh","layers":6,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn6x500","training":"standard","activation":"hardtanh","layers":6,"eps":"8/255","our":None,"baseline":"\\xmark"},
{"dataset":"CIFAR10","network":"fcn7x1024","training":"standard","activation":"hardtanh","layers":7,"eps":"8/255","our":None,"baseline":"\\xmark"},


]




import pandas as pd
import os

def load_csv(folder="./precision_results"):
    results = []
    table = None

    for fname in os.listdir(folder): # deal with each csv

        results = []  # reset per file to avoid cross-file contamination

        if "deeppoly" in fname:
            table = TABLE1

        elif "deepz" in fname:
            table = TABLE2


        if "mnist" in fname:
            dataset = "MNIST"
            eps = "0.005"
        elif "cifar" in fname:
            dataset = "CIFAR10"
            eps = "8/255"


        if not fname.endswith(".csv"):
            continue

        df = pd.read_csv(os.path.join(folder, fname))

        for _, row in df.iterrows(): # deal with each row in the csv
            
            network = row["fname"]

            #print(network)

            network = network.lower()

            if "relu6" in network:
                activation = "relu6"
            elif "hardsigmoid" in network:
                activation = "hardsigmoid"
            elif "hardswish" in network:
                activation = "hardswish"
            elif "hardtanh" in network:
                activation = "hardtanh"
            elif "relu" in network and "relu6" not in network:
                activation = "relu"
            elif "gelu" in network:
                activation = "gelu"
            elif "elu" in network and "gelu" not in network:
                activation = "elu"
            else:
                activation = None

            if "pgd" in network:
                training = "pgd"
            elif "diffai" in network:
                training = "diffai"
            else:
                training = "standard"

            import re
            m = re.search(r"(\d+)x(\d+)", network)
            if m:
                layers = int(m.group(1))
                width = int(m.group(2))
                net = f"fcn{layers}x{width}"
            elif "conv" in network:
                net = "conv"
                if "small" in network:
                    layers = 3
                elif "med" in network:
                    layers = 6
                else:
                    layers = None
            elif "3_50" in network:
                net = "fcn3x50"
                layers = 3
            elif "3_100" in network:
                net = "fcn3x100"
                layers = 3
            elif "6_500" in network:
                net = "fcn6x500"
                layers = 6
            elif "6_100" in network:
                net = "fcn6x100"
                layers = 6
            elif "4_100" in network:
                net = "fcn4x100"
                layers = 4
            elif "4_1024" in network:
                net = "fcn4x1024"
                layers = 4
            elif "7_1024" in network:
                net = "fcn7x1024"
                layers = 7
            elif "9_200" in network:
                net = "fcn9x200"
                layers = 9
            else:
                net = None
                layers = None


            results.append({
                "dataset": dataset,
                "activation": activation,
                "training": training,
                "network": net,
                "layers": layers,
                "eps": eps,
                "precision": row["precision"],
                "source": fname.lower(),  
            })

            #print(results)
            #break
        


        for entry in table:
            for r in results:
                if (
                    entry["dataset"] == r["dataset"]
                    and entry["network"] == r["network"]
                    and entry["training"] == r["training"]
                    and entry["activation"] == r["activation"]
                    and entry["eps"] == r["eps"]
                    and entry["layers"] == r["layers"]
                ):
                    if "gpt" in r["source"]:
                        entry["our"] = f"{r['precision']:.4f}"
                    elif "constraintflow" in r["source"]:
                        entry["baseline"] = f"{r['precision']:.4f}"



        #break



def print_table(TABLE):

    col_widths = {
        "dataset": 10,
        "network": 12,
        "training": 10,
        "activation": 12,
        "layers": 8,
        "eps": 8,
        "our": 10,
        "baseline": 12,
    }

    print(
        f"{'Dataset':<{col_widths['dataset']}}"
        f"{'Network':<{col_widths['network']}}"
        f"{'Training':<{col_widths['training']}}"
        f"{'Activation':<{col_widths['activation']}}"
        f"{'Layers':<{col_widths['layers']}}"
        f"{'eps':<{col_widths['eps']}}"
        f"{'OurWork':<{col_widths['our']}}"
        f"{'Handcrafted':<{col_widths['baseline']}}"
    )

    print("-" * sum(col_widths.values()))


    for e in TABLE:
        our = e["our"] if e["our"] is not None else ""
        base = e["baseline"] if e["baseline"] is not None else ""



        print(
            f"{e['dataset']:<{col_widths['dataset']}}"
            f"{e['network']:<{col_widths['network']}}"
            f"{e['training']:<{col_widths['training']}}"
            f"{e['activation']:<{col_widths['activation']}}"
            f"{e['layers']:<{col_widths['layers']}}"
            f"{e['eps']:<{col_widths['eps']}}"
            f"{our:<{col_widths['our']}}"
            f"{base:<{col_widths['baseline']}}"
        )
  
if __name__ == "__main__":
    load_csv()

    print("\n\n=============================DeepPoly===========================================")
    print_table(TABLE1)
    print("================================================================================\n")

    print("\n\n=============================DeepZ===========================================")
    print_table(TABLE2)
    print("================================================================================\n")
