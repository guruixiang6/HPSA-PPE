"""Fit and freeze the residual refiner using the disjoint SH17 lists."""
from argparse import ArgumentParser

from hpsa_ppe.prepare import calibrate_sh17


def main():
    ArgumentParser(description=__doc__).parse_args()
    print(calibrate_sh17())


if __name__ == "__main__":
    main()
