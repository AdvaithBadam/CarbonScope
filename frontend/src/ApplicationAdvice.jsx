import React from 'react';

export const decisions = {
  verify_trees: [
    'Review existing trees before applying',
    'The 2021 map indicates substantial existing tree cover. To make a case for new planting, you need to show what would happen here without the project and what additional benefit the project would deliver.',
    'Gather dated imagery and a current tree survey. Mark where new planting or restoration would take place and explain how it would change the baseline.',
    'orange', 5
  ],
  water_conflict: [
    'This boundary looks unsuitable for non-wetland forestry',
    'Much of the mapped parcel is water or wetland. BM FR05.002 excludes land in the wetland category.',
    'Pause application preparation. Verify the current shoreline and wetland status on site. If your intended planting area is on adjoining dry land, screen that actual boundary.',
    'red', 3
  ],
  verify_wetland: [
    'Confirm wetland status before applying',
    'Water, wetland or mangrove mapping raises a question about whether BM FR05.002 applies.',
    'Obtain current site evidence identifying wetlands and the proposed planting area. Confirm which methodology fits before preparing the application.',
    'orange', 3
  ],
  check_farming: [
    'Proceed to a field feasibility assessment',
    'The parcel appears predominantly cultivated. A forestry project would need to account for the existing agricultural use and what the proposed planting would change.',
    'Map the fields you intend to plant, document current farming and any displacement, and check wetland status, soils and planting plans before submitting.',
    'green', 4
  ],
  verify_planting_area: [
    'Confirm there is a plantable area before applying',
    'The dominant mapped land cover raises doubts about how much of the parcel could support planting.',
    'Survey the parcel, identify the land available for planting and screen the surveyed planting boundary.',
    'orange', 3
  ],
  explore_planting: [
    'Proceed to a field feasibility assessment',
    'The historical map shows no major water or existing-tree flag under the pilot thresholds. Current conditions and the proposed project still need review.',
    'Confirm non-wetland status on site and document current vegetation, soil disturbance, the planting plan and the expected benefit over the baseline.',
    'green', 3
  ]
};

export default function ApplicationAdvice({kind}) {
  const advice = decisions[kind];
  if (!advice) return <p>Submit the boundary again to get an application recommendation.</p>;
  const [title, reason, action, tone, page] = advice;
  return <section>
    <span className={'verdict '+tone}>BM FR05.002 · Preliminary assessment</span>
    <h2>{title}</h2><p>{reason}</p>
    <strong>Before you apply</strong><p>{action}</p>
    <p>Based on the 2021 map and provisional CarbonScope indicators. Formal eligibility requires project evidence and validation. <a href={'https://beeindia.gov.in/WriteReadData/RTF1984/RTF-PDF-497b2256ef03c1de_1776061272.pdf#page='+page} target="_blank" rel="noreferrer">Read the BEE methodology</a></p>
  </section>;
}
