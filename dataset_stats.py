"""Generate dataset statistics for the VPR project."""

import argparse
import json
from pathlib import Path

import numpy
import pandas
from sklearn.neighbors import NearestNeighbors

from datasets.train_dataset import group_gsv_images
from datasets.test_dataset import benchmark_sets
from datasets.transforms import list_images


EARTH_RADIUS_METERS = 6371008.8
DISTANCE_THRESHOLD_METERS = 25


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data")
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/dataset_stats.json")
    )

    arguments = parser.parse_args()

    # 1. Load all GSV-XS places

    places = group_gsv_images(
        arguments.data_root / "gsv_xs/train",
        min_images_per_place=1
    )

    images_per_place = []

    for images in places.values():
        images_per_place.append(len(images))

    images_per_place = numpy.array(images_per_place)

    total_images = int(images_per_place.sum())
    total_places = len(places)

    assert total_images == 529506
    assert total_places == 64394

    dataset_statistics = {}

    # 2. Calculate general GSV-XS statistics

    images_per_place_distribution = {}

    image_counts_distribution = pandas.Series(
        images_per_place
    ).value_counts().sort_index()

    for number_of_images, number_of_places in image_counts_distribution.items():

        images_per_place_distribution[str(number_of_images)] = int(
            number_of_places
        )

    dataset_statistics["gsv_xs_statistics"] = {
        "total_images": total_images,
        "total_places": total_places,
        "min_images_per_place": int(images_per_place.min()),
        "max_images_per_place": int(images_per_place.max()),
        "mean_images_per_place": round(float(images_per_place.mean()), 2),
        "median_images_per_place": float(numpy.median(images_per_place)),
        "images_per_place_distribution": images_per_place_distribution
    }

    # 3. Calculate dataset sizes

    dataset_statistics["datasets"] = {
        "GSV-XS": {
            "total_images": total_images,
            "purpose": "training and validation"
        }
    }

    for dataset_name, reference_folder, query_subsets in benchmark_sets(
        arguments.data_root
    ):

        number_of_reference_images = len(
            list_images(reference_folder)
        )

        query_image_counts = {}

        for subset_name, query_folder in query_subsets:

            number_of_query_images = len(
                list_images(query_folder)
            )

            query_image_counts[subset_name] = number_of_query_images

        total_query_images = sum(query_image_counts.values())

        total_dataset_images = (
            number_of_reference_images + total_query_images
        )

        dataset_statistics["datasets"][dataset_name] = {
            "reference_images": number_of_reference_images,
            "query_images": query_image_counts,
            "total_images": total_dataset_images,
            "purpose": "testing"
        }

    # 4. Analyse different numbers of images sampled per place

    dataset_statistics["sampling_analysis"] = {}

    sampling_values = (2, 3, 4, 5, 6, 8)

    for sampled_images_per_place in sampling_values:

        # A place is eligible if it contains enough images

        eligible_image_counts = images_per_place[
            images_per_place >= sampled_images_per_place
        ]

        number_of_eligible_places = len(eligible_image_counts)

        number_of_excluded_places = (
            total_places - number_of_eligible_places
        )

        number_of_eligible_images = int(
            eligible_image_counts.sum()
        )

        places_retained_percentage = (
            100 * number_of_eligible_places / total_places
        )

        images_retained_percentage = (
            100 * number_of_eligible_images / total_images
        )

        dataset_statistics["sampling_analysis"][
            str(sampled_images_per_place)
        ] = {
            "eligible_places": number_of_eligible_places,
            "excluded_places": number_of_excluded_places,
            "eligible_images": number_of_eligible_images,
            "places_retained_percentage": round(places_retained_percentage, 2),
            "images_retained_percentage": round(images_retained_percentage, 2)
        }

    # 5. Extract geographical coordinates from image filenames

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

    assert len(image_locations_table) == total_images

    # 6. Calculate the geographical centre of each place

    place_centres = image_locations_table.groupby("place_id")[
        ["latitude", "longitude"]
    ].mean()

    # Convert geographical coordinates into radians

    centre_coordinates = numpy.radians(
        place_centres.to_numpy()
    )

    # 7. Find the nearest distinct geographical place

    nearest_neighbor_search = NearestNeighbors(
        n_neighbors=2,
        algorithm="ball_tree",
        metric="haversine"
    )

    nearest_neighbor_search.fit(centre_coordinates)

    distances, neighbor_indices = nearest_neighbor_search.kneighbors(
        centre_coordinates
    )

    # The first neighbour is the place itself.
    # The second neighbour is the nearest distinct place.

    nearest_place_indices = neighbor_indices[:, 1]

    original_place_indices = numpy.arange(
        len(place_centres)
    )

    assert numpy.all(
        nearest_place_indices != original_place_indices
    )

    # Convert Haversine distances from radians into metres

    nearest_distances_meters = (
        distances[:, 1] * EARTH_RADIUS_METERS
    )

    # Identify places with a distinct neighbouring place within 25 metres

    nearby_places_mask = (
        nearest_distances_meters < DISTANCE_THRESHOLD_METERS
    )

    number_of_nearby_places = int(
        nearby_places_mask.sum()
    )

    nearby_places_percentage = (
        100 * number_of_nearby_places / total_places
    )

    # 8. Store geographical proximity statistics

    dataset_statistics["spatial_analysis"] = {

        "place_representation": "mean latitude and longitude",

        "distance_metric": "haversine",

        "distance_threshold_m": DISTANCE_THRESHOLD_METERS,

        "minimum_distance_m": round(
            float(nearest_distances_meters.min()), 2
        ),

        "maximum_distance_m": round(
            float(nearest_distances_meters.max()), 2
        ),

        "mean_distance_m": round(
            float(nearest_distances_meters.mean()), 2
        ),

        "median_distance_m": round(
            float(numpy.median(nearest_distances_meters)), 2
        ),

        "places_within_25m": number_of_nearby_places,

        "places_within_25m_percentage": round(
            nearby_places_percentage, 2
        )
    }

    # 9. Save dataset statistics as a JSON file

    output_path = arguments.output

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path.write_text(
        json.dumps(dataset_statistics, indent=4)
    )

    print("Statistics saved to:", output_path)


if __name__ == "__main__":
    main()