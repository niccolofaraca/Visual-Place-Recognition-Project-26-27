"""Generate a spatially disjoint training-validation split for GSV-XS."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy
import pandas
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors

from datasets.train_dataset import group_gsv_images


EARTH_RADIUS_METERS = 6371008.8
DISTANCE_THRESHOLD_METERS = 25
RANDOM_SEED = 42
VALIDATION_FRACTION = 0.1


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train-dir",
        type=Path,
        default=Path("data/gsv_xs/train")
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/gsv_xs_spatial_90_10.json")
    )

    arguments = parser.parse_args()

    # 1. Load all geographical places

    places = group_gsv_images(
        arguments.train_dir,
        min_images_per_place=1
    )

    # 2. Extract geographical coordinates from image filenames

    image_locations = []

    for place_id, images in places.items():

        for image in images:

            filename_fields = image.name.split("@")

            latitude = float(filename_fields[5])
            longitude = float(filename_fields[6])

            image_locations.append({
                "place_id": place_id,
                "latitude": latitude,
                "longitude": longitude
            })

    image_locations_table = pandas.DataFrame(image_locations)

    assert len(image_locations_table) == 529506
    assert len(places) == 64394

    # 3. Calculate the geographical centre of each place

    place_centres = image_locations_table.groupby("place_id")[
        ["latitude", "longitude"]
    ].mean()

    # Convert coordinates into radians for Haversine distance

    centre_coordinates = numpy.radians(
        place_centres.to_numpy()
    )

    search_radius = DISTANCE_THRESHOLD_METERS / EARTH_RADIUS_METERS

    # 4. Identify geographically close place centres

    centre_search = NearestNeighbors(
        algorithm="ball_tree",
        metric="haversine"
    )

    centre_search.fit(centre_coordinates)

    centre_graph = centre_search.radius_neighbors_graph(
        centre_coordinates,
        radius=search_radius,
        mode="connectivity"
    )

    # 5. Identify geographically close individual images

    # Repeated coordinates do not need to be searched multiple times

    unique_image_locations = image_locations_table.drop_duplicates()

    image_coordinates = numpy.radians(
        unique_image_locations[["latitude", "longitude"]].to_numpy()
    )

    # Associate each image with its corresponding place index

    image_place_indices = place_centres.index.get_indexer(
        unique_image_locations["place_id"]
    )

    assert numpy.all(image_place_indices >= 0)

    image_search = NearestNeighbors(
        algorithm="ball_tree",
        metric="haversine"
    )

    image_search.fit(image_coordinates)

    close_place_pairs = set()

    # Process images in groups to reduce memory consumption

    chunk_size = 8192

    for start_index in range(0, len(image_coordinates), chunk_size):

        end_index = min(
            start_index + chunk_size,
            len(image_coordinates)
        )

        current_image_coordinates = image_coordinates[
            start_index:end_index
        ]

        nearby_image_indices = image_search.radius_neighbors(
            current_image_coordinates,
            radius=search_radius,
            return_distance=False
        )

        number_of_neighbors = []

        for neighbors in nearby_image_indices:
            number_of_neighbors.append(len(neighbors))

        source_place_indices = numpy.repeat(
            image_place_indices[start_index:end_index],
            number_of_neighbors
        )

        target_image_indices = numpy.concatenate(
            nearby_image_indices
        )

        target_place_indices = image_place_indices[
            target_image_indices
        ]

        # Keep distinct place pairs and exclude reversed duplicates

        valid_pair_mask = source_place_indices < target_place_indices

        valid_source_places = source_place_indices[valid_pair_mask]
        valid_target_places = target_place_indices[valid_pair_mask]

        close_place_pairs.update(zip(
            valid_source_places,
            valid_target_places
        ))

    # 6. Construct the image-level geographical graph

    image_graph_edges = numpy.array(
        list(close_place_pairs),
        dtype=int
    ).reshape(-1, 2)

    source_nodes = image_graph_edges[:, 0]
    target_nodes = image_graph_edges[:, 1]

    edge_values = numpy.ones(len(image_graph_edges))

    image_graph = coo_matrix(
        (edge_values, (source_nodes, target_nodes)),
        shape=centre_graph.shape
    ).tocsr()

    # Combine information from place centres and individual images

    geographical_graph = centre_graph.maximum(image_graph)

    # 7. Identify geographical groups

    number_of_groups, place_group_identifiers = connected_components(
        geographical_graph,
        directed=False
    )

    group_sizes = numpy.bincount(place_group_identifiers)

    assert group_sizes.sum() == len(places)

    # 8. Generate the training-validation split

    random_generator = numpy.random.default_rng(RANDOM_SEED)

    shuffled_groups = random_generator.permutation(
        number_of_groups
    )

    target_validation_places = round(
        len(places) * VALIDATION_FRACTION
    )

    cumulative_place_counts = numpy.cumsum(
        group_sizes[shuffled_groups]
    )

    difference_from_target = numpy.abs(
        cumulative_place_counts - target_validation_places
    )

    number_of_validation_groups = numpy.argmin(
        difference_from_target
    ) + 1

    validation_groups = shuffled_groups[
        :number_of_validation_groups
    ]

    validation_mask = numpy.isin(
        place_group_identifiers,
        validation_groups
    )

    training_mask = numpy.logical_not(validation_mask)

    training_ids = sorted(
        place_centres.index[training_mask]
    )

    validation_ids = sorted(
        place_centres.index[validation_mask]
    )

    # 9. Verify dataset integrity

    training_place_set = set(training_ids)
    validation_place_set = set(validation_ids)

    assert training_place_set.isdisjoint(validation_place_set)

    preserved_places = training_place_set.union(validation_place_set)

    assert preserved_places == set(places)

    # 10. Generate the split hash

    split = {
        "train": training_ids,
        "validation": validation_ids
    }

    serialized_split = json.dumps(
        split,
        separators=(",", ":")
    )

    split_hash = hashlib.sha256(
        serialized_split.encode()
    ).hexdigest()

    # 11. Save the final split

    split_data = {
        "dataset": "GSV-XS",
        "seed": RANDOM_SEED,
        "validation_fraction": VALIDATION_FRACTION,
        "distance_threshold_m": DISTANCE_THRESHOLD_METERS,
        "distance_metric": "haversine",
        "split_strategy": "spatially_disjoint",
        "grouping_criterion": "place_centres_and_individual_images",
        "split_hash": split_hash,
        "train": training_ids,
        "validation": validation_ids
    }

    output_path = arguments.output

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Protect the existing split from accidental changes

    if output_path.exists():

        saved_split = json.loads(output_path.read_text())

        assert saved_split["train"] == training_ids
        assert saved_split["validation"] == validation_ids
        assert saved_split["split_hash"] == split_hash

    else:

        output_path.write_text(
            json.dumps(split_data, indent=4)
        )

    print("Geographical groups:", number_of_groups)
    print("Training places:", len(training_ids))
    print("Validation places:", len(validation_ids))
    print("SHA-256:", split_hash)
    print("Split saved and verified:", output_path)


if __name__ == "__main__":
    main()