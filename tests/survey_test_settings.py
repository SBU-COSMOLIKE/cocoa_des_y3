"""DES Y3 inputs for the shared survey test drivers."""

SETTINGS = {
    "covariance": {
        "adapter": "des_y3_covariance",
        "source": "EXAMPLE_EVALUATE_COVARIANCE.yaml",
        "joint": False,
        "matched_derivatives": True,
        "cluster_precision": False,
        "highest": None,
    },
    "redshift_physical_covariance": True,
}
