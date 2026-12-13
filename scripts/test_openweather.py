
import json
import sys
from pathlib import Path

# Ensure the project root is on sys.path when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.openweather import get_city_information


def main():

    try:
        city_info = get_city_information()

        print("\nAPI CONNECTION SUCCESSFUL!")
        print("\nCity Information:")

        print(json.dumps(city_info, indent=4))

        # Save the result for later inspection
        output_dir = PROJECT_ROOT / "data" / "processed"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / "islamabad_city_info.json"

        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(city_info, file, indent=4)

        print(f"\nInformation saved to: {output_file}")

    except Exception as error:

        print("\nAPI CONNECTION FAILED!")
        print("Error:", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
