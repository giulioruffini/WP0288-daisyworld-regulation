# Daisyworld simulator

The [simulator](https://www.giulioruffini.com/gaia/simulator.html) runs the two models of WP0288 in a browser. In the main model daisies always cover the planet (Algorithm 1). In the demographic extension heat and cold damage the health of the daisies, unhealthy daisies can die, and ground stays bare until a seed lands on it (Section 2.6 and Supplement S8). You set the star, the ground and the rules of life and death, switch off competition or communication, and compare two planets under the same light. The page draws the persistence score, the temperature error, the shades and the health of the daisies, and repeats a test over a range of values. A population whose last daisy dies has collapsed and scores zero. When communication is disrupted, you choose what no longer feels the planet's temperature: which daisies become parents, how many seeds they shed, or their health and death. The mutation size can be the same for all daisies, or offspring can inherit it with small changes, so that it evolves (Supplement S1.11). A saved run comes with a PDF of its scores, settings and traces.

| File | Content |
|---|---|
| `daisyworld.js` | The model, without dependencies. It runs in a browser and in Node |
| `index.html` | The page. Open it from this folder |
| `run_pdf.js` | Writes the PDF of a saved run |
| `manual.pdf` | The rules with all equations, both algorithms, the constants and the use of the page |
| `build.js` | `node build.js OUT.html` writes the page, the model and the manual as one file |
| `tests/` | `node tests/core_tests.js`, `node tests/independent_checks.js` and `node tests/revision_6.js` check the rules |

The results of the paper come from the Python programs in [`src/daisyworld`](../src/daisyworld/) and [`experiments/healthy_life`](../experiments/healthy_life/), and this program was written separately. The proposed rules in the menu of cases are a variant with an endurance of three lifetimes, six seeds per update and a risk of death that rises as health falls. The page calls an update a tick.
