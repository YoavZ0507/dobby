import argparse
import math


KILOMETERS_PER_MILE = 1.609344


def km_to_miles(kilometers: float) -> float:
    return kilometers / KILOMETERS_PER_MILE


def miles_to_km(miles: float) -> float:
    return miles * KILOMETERS_PER_MILE


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert kilometers and miles.")
    parser.add_argument("direction", choices=("km-to-mi", "mi-to-km"))
    parser.add_argument("distance", type=float)
    args = parser.parse_args()

    if not math.isfinite(args.distance):
        parser.error("distance must be a finite number")
    if args.distance < 0:
        parser.error("Invalid input. Distance must be zero or greater.")

    if args.direction == "km-to-mi":
        print(f"{km_to_miles(args.distance):.10g} mi")
    else:
        print(f"{miles_to_km(args.distance):.10g} km")


if __name__ == "__main__":
    main()
