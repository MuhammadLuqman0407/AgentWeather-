import json
import sys
from pathlib import Path

# Ensure the project root is on sys.path when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.aqicn import get_aqicn_overview


def main():

    try:
        aqicn_info = get_aqicn_overview()

        print("\nAPI CONNECTION SUCCESSFUL!")
        print("\nAQICN Information:")

        print(json.dumps(aqicn_info, indent=4))

        # Save the result for later inspection
        output_dir = PROJECT_ROOT / "data" / "processed"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / "islamabad_aqicn_info.json"

        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(aqicn_info, file, indent=4)

        print(f"\nInformation saved to: {output_file}")

    except Exception as error:

        print("\nAPI CONNECTION FAILED!")
        print("Error:", error)
        sys.exit(1)


if __name__ == "__main__":
    main()

