import tree from './examples/tree-cover.geojson?raw';
import crop from './examples/cropland.geojson?raw';
import water from './examples/water-edge.geojson?raw';

// Counts of unmasked pixel centres from ESA WorldCover 2021 v200, tile N12E075.
export const examples = [
  {
    id: 'tree-cover', label: 'Tree-covered parcel', assessment: 'verify_trees', parcel: JSON.parse(tree),
    counts: [['Tree cover', 14149], ['Grassland', 243], ['Built-up land', 8]],
    finding: 'Review existing tree cover',
    guidance: 'Most of this boundary was mapped as tree cover. Check dated imagery and land-use records to establish what was already growing here before proposing new planting.'
  },
  {
    id: 'cropland', label: 'Cropland mosaic', assessment: 'check_farming', parcel: JSON.parse(crop),
    counts: [['Cropland', 9977], ['Tree cover', 4010], ['Shrubland', 393], ['Grassland', 20]],
    finding: 'Investigate the planting area',
    guidance: 'This boundary includes both cultivated and tree-covered areas. Check which fields are still farmed, how they are used, and which area the landowner actually proposes to plant.'
  },
  {
    id: 'water-edge', label: 'Water-dominated parcel', assessment: 'water_conflict', parcel: JSON.parse(water),
    counts: [['Permanent water', 13427], ['Grassland', 858], ['Cropland', 102], ['Shrubland', 12], ['Tree cover', 1]],
    finding: 'Check for a water or wetland conflict',
    guidance: 'Most of this boundary was mapped as permanent water. Verify the shoreline and wetland status before considering the non-wetland forestry methodology BM FR05.002.'
  }
];
export function matchExample(geometry) {
  return examples.find(({parcel}) => JSON.stringify(parcel.geometry.coordinates) === JSON.stringify(geometry?.coordinates));
}
