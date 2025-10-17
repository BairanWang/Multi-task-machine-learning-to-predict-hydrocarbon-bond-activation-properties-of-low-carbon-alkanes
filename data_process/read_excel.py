import json
import pandas as pd


def read_excel(file_path):
    data = pd.read_excel(file_path).to_dict("records")
    return data


def convert_to_jsonl(dataset, output_path):
    ret = []
    for data in dataset:
        ret.append({
            ""
        })
    with open(output_path, "w") as f:
        for record in dataset:
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    dataset = read_excel("data.xlsx")
    