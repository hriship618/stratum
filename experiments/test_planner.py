import stratum_native


def main():
    layers = [((3, 2, 1, 1), (3, 2, 1, 1))]

    plans = stratum_native.plan_network(
        layers, 512, 512, 64, 64
    )

    print("Number of tiles:", len(plans))
    print("First tile plan:", plans[0])

    assert len(plans) == 16


if __name__ == "__main__":
    main()