import re
import argparse


def main():
    parser = argparse.ArgumentParser(description="Setup VSCode.")
    parser.add_argument("--isaaclab_path", type=str, help="The absolute path to your Isaac Lab installation.")
    args = parser.parse_args()

    isaac_lab_dir = args.isaaclab_path

    with open("./.vscode/settings.json", "r") as file:
        settings = file.read()

    matches = re.search(r"\"python.analysis.extraPaths\": \[.*?\]", settings, flags=re.MULTILINE | re.DOTALL)
    matches = matches.group(0)
    matches = matches.split('"python.analysis.extraPaths": [')[-1]
    paths = matches.split("]")[0]

    path_names = paths.split(",")
    path_names = [path_name.strip().strip('"') for path_name in path_names]
    path_names = ['"' + path_name + '"' for path_name in path_names if len(path_name) > 0]
    path_names = ",\n\t\t".expandtabs(4).join(path_names) + ",\n\t\t"

    isaac_lab_libs = [
        "source/extensions/omni.isaac.lab_tasks",
        "source/extensions/omni.isaac.lab_assets",
        "source/extensions/omni.isaac.lab",
    ]

    lib_paths = ['"' + isaac_lab_dir + "/" + lab_name + '"' for lab_name in isaac_lab_libs if len(isaac_lab_libs) > 0]
    lib_paths = ",\n\t\t".expandtabs(4).join(lib_paths)

    settings = re.sub(
        r"\"python.analysis.extraPaths\": \[.*?\]",
        '"python.analysis.extraPaths": [\n\t\t'.expandtabs(4) + path_names + lib_paths + "\n\t]".expandtabs(4),
        settings,
        flags=re.DOTALL,
    )

    with open("./.vscode/settings.json", "w") as file:
        file.write(settings)


if __name__ == "__main__":
    main()
