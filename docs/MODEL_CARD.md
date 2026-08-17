# Model card — release template

| Field | Value |
| --- | --- |
| Base model | `runwayml/stable-diffusion-v1-5` |
| Adapter | `PENDING` |
| Rank / alpha | `16 / PENDING` |
| Training images | `PENDING` |
| Seed | `42` |
| Resolution | `512` |
| Device | `Record the device used for the measured release` |
| Dataset manifest hash | `PENDING` |

## Intended use

Generate rough black-line icon concepts for experimentation, ideation, and user-interface mockups. Outputs require human review before use in a product.

## Limitations

Outputs can contain distorted outlines, disconnected strokes, unwanted text, duplicate objects, or poor object recognition. The adapter is not a vector generator, does not guarantee an SVG-compatible result, and does not replace a designed icon system.
