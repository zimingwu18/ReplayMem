from pathlib import Path
import sys
import zipfile

source=Path(sys.argv[1])
target=Path(sys.argv[2])
target.mkdir(parents=True,exist_ok=True)
for filename in (
    "json_2.1.1_json.zip", "json_2.1.1_pddl.zip", "json_2.1.3_tw-pddl.zip",
):
    with zipfile.ZipFile(source/filename) as archive:
        archive.extractall(target)
print(target)
