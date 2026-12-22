# Pet Photo Coach

A static web app for the PetFinder.my AI Fur Good hackathon. A rescuer adds a few photos of one pet; a small image model scores each photo **inside the browser** and says which one to show first. Comparing more photos (Pro Coach) is unlocked with a donation to a rescue fund. Payments are simulated.

## Folder

```
pet-photo-coach/
  index.html        page and styles
  app.js            model loading, photo scoring, results, simulated donation
  model/            you add these two files from your notebook outputs folder:
    photo_scorer_int8.onnx      (from notebook 2c; or photo_scorer_onepass.onnx if 2c said int8 is not safe)
    photo_scorer_info.json      (from notebook 2b: score percentiles and accuracy)
```

The app uses the first model file it finds, in this order: `photo_scorer_int8.onnx`, `photo_scorer_onepass.onnx`, `photo_scorer.onnx`.

## Run it on your computer

Browsers block the model when the page is opened by double-clicking, so start a tiny local server:

```
cd pet-photo-coach
python -m http.server 8000
```

Then open http://localhost:8000. The first load downloads the model (about 23 MB for int8); after that the browser caches it.

## Check it gives the same scores as the notebook

Upload the 8 photos from `petfinder-pawpularity-score/test/` (Pro Coach, or 3 at a time). Each score should match the `test_photo_scores` in `outputs/shrink_check.json` within about 0.5 points; browsers resize images slightly differently from Python. In testing, the difference was at most 0.3 points.

## Put it online for free (judges need a public link)

**GitHub Pages:** create a public repository, upload the folder (including `model/`; files must be under 100 MB, the int8 model is about 23 MB), then *Settings → Pages → Deploy from branch → main*. The site appears at `https://<username>.github.io/<repo>/`.

**Hugging Face Spaces:** *New Space → Static*, then upload the files. Large files are handled automatically.

Keep the link online until judging ends (30 April 2027).

## How the money works (for the writeup)

| Question | Answer in this demo |
|---|---|
| Who pays? | Anyone who wants to compare more than 3 photos: pet owners, and rescuers who can afford it. Rescuers can always use the free plan. |
| How much? | Pay what you like: RM 5, 10 or 20. |
| Where does it go? | To a rescue fund for food and vet care (PetFinder.my's fund in a live version), minus the payment provider's fee (assumed 3%). The *Where the money goes* panel shows the split. |
| What is simulated? | The payment itself. No card details are collected; the button records a demo donation in this browser only. |
| What a live version needs | A real payment provider's hosted checkout, and a small server endpoint that unlocks Pro only after the provider confirms the payment (never trust the browser alone). Free-plan limits would also be enforced there, together with rate limits to stop bots. |

## Running cost

- **Inference:** $0 on the server. The model runs on the user's device (about 40 ms per photo on a laptop CPU in Python; expect it to be somewhat slower in a browser, so time it on a phone for the writeup).
- **Hosting:** static files only. GitHub Pages and Hugging Face Spaces are free at this scale. On a paid CDN, the cost is roughly the model download: about 23 MB per new user, so about 23 GB per 1,000 new users per month; check your provider's price per GB to turn this into money.

## Model facts (from the notebooks)

- DINOv2-Small image features + ridge regression, trained on 9,912 Pawpularity photos, partly on targets from an ensemble of 7 large models (knowledge distillation).
- Held-out (5-fold, near-duplicates grouped) RMSE 17.84 against 20.59 for always guessing the average. It picks the better of two clearly different photos (real scores more than 20 points apart) 77% of the time.
- It measures attention (page views on past listings), not adoption or donations. The app shows percentiles and calls close results a tie, because the model is unsure when two photos are similar.

Not affiliated with or endorsed by PetFinder.my.
