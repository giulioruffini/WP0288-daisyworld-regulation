"""Build the standalone WP0288 trial reader from the saved eligibility register."""
from argparse import ArgumentParser
from base64 import b64encode
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ORDER = [
    ("closed", "closed"), ("separate", "closed"),
    ("closed", "separate"), ("separate", "separate"),
    ("thermal", "thermal"), ("separate", "thermal"), ("thermal", "separate"),
]


def make_page(data):
    table = pd.read_csv(data)
    blocks = []
    for source, test in ORDER:
        block = table.loc[(table.evolution == source) & (table.test == test)]
        block = block.set_index(["seed", "phase", "cycle"]).sort_index()
        assert block.index.equals(pd.MultiIndex.from_product([range(12001,12101),range(1,31),[1,2]]))
        counts = block[[f"n{i:02d}" for i in range(1,31)]].to_numpy(dtype="<u2")
        assert counts.max() <= 8000
        # Three integers per cycle precede the 30 counts. Use millikelvins for the plot.
        hot = block.all_hot.to_numpy()
        cold = block.all_cold.to_numpy()
        errors = (1000*block.rms_continuation).round().to_numpy()
        assert errors.max() < 65535
        assert np.array_equal(hot+cold, (counts==0).sum(axis=1))
        assert not np.any((hot>0) & (cold>0))
        assert np.all((block.status=="completed").to_numpy().reshape(-1,2)
                      == np.logical_and.accumulate((counts>0).all(axis=1).reshape(-1,2),axis=1))
        blocks.append(np.column_stack((hot,cold,errors,counts)).astype("<u2"))
    packed = np.concatenate(blocks)
    assert packed.shape == (42000,33)
    template = (HERE / "eligibility_template.html").read_text()
    assert template.count("REGISTER_DATA")==1
    return template.replace("REGISTER_DATA", b64encode(packed.tobytes()).decode("ascii"))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--data",type=Path,default=HERE/"data/eligibility.csv.gz")
    args=parser.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(make_page(args.data))
    print("WP0288. Seven conditions, 21,000 starts, two cycles and 30 readings per cycle.")
