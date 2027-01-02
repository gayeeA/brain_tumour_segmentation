"""End-to-end browser test of the Streamlit app: upload -> preview -> inference -> view -> download.

Usage: (terminal 1) streamlit run app.py   (terminal 2) python tests/e2e_app_test.py
Needs `pip install playwright` and a Chromium install.
"""
import glob, os, sys, tempfile
import nibabel as nib
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = os.environ.get("APP_URL", "http://localhost:8501")
SHOTS = os.environ.get("SHOTS", os.path.join(ROOT, "documentation", "screenshots"))
os.makedirs(SHOTS, exist_ok=True)
tmp = tempfile.mkdtemp()
results = []

def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(("PASS" if ok else "FAIL"), name, detail, flush=True)

# inputs derived from the bundled samples
slice_path = sorted(f for f in glob.glob(os.path.join(ROOT, "sample_data", "slices", "*.tif")) if "_mask" not in f)[0]
im = nib.load(os.path.join(ROOT, "sample_data", "volume_case", "image.nii.gz"))
data = np.asanyarray(im.dataobj)
mods = {}
for i, m in enumerate(("FLAIR", "T1", "T1ce", "T2")):
    mods[m] = os.path.join(tmp, f"{m}.nii.gz"); nib.save(nib.Nifti1Image(data[..., i], im.affine), mods[m])
jpg = os.path.join(tmp, "photo.jpg"); Image.new("RGB", (256, 256), (90, 90, 90)).save(jpg)
gray = os.path.join(tmp, "gray.png"); Image.new("L", (256, 256), 90).save(gray)
bad = os.path.join(tmp, "broken.nii.gz"); open(bad, "wb").write(b"not a nifti")

def settle(page):
    page.wait_for_timeout(1500)
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=900000)
    page.wait_for_timeout(1200)

def shot(page, name):
    h = page.evaluate("() => document.querySelector('[data-testid=\"stMain\"]').scrollHeight")
    page.set_viewport_size({"width": 1400, "height": min(max(h + 40, 800), 2600)})
    page.wait_for_timeout(900)
    page.evaluate("() => document.querySelector('[data-testid=\"stMain\"]').scrollTo(0, 0)")
    page.wait_for_timeout(500)
    page.screenshot(path=os.path.join(SHOTS, name))
    page.set_viewport_size({"width": 1400, "height": 900})

def upload(page, index, path):
    page.locator("input[type=file]").nth(index).set_input_files(path); settle(page)

def body(page):
    return page.inner_text("body")

def download(page, label):
    with page.expect_download() as d:
        page.get_by_text(label).click()
    out = os.path.join(tmp, d.value.suggested_filename); d.value.save_as(out); return out

with sync_playwright() as p:
    browser = p.chromium.launch(channel=os.environ.get("BROWSER_CHANNEL"))   # e.g. chrome
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    page.goto(URL); page.get_by_text("Brain Tumour Segmentation from MRI").wait_for(timeout=180000); settle(page)
    check("app starts", "Traceback" not in body(page))
    shot(page, "01_home.png")

    upload(page, 0, slice_path)
    check("2D slice preview", "FLAIR" in body(page) and "Segment tumour" in body(page))
    page.get_by_role("button", name="Segment tumour").click(); settle(page)
    check("2D slice inference and overlay", "Predicted mask" in body(page))
    shot(page, "02_slice_result.png")
    m = np.array(Image.open(download(page, "Download mask (PNG)")))
    check("2D mask download", m.shape == (256, 256) and set(np.unique(m)) <= {0, 255}, f"{m.shape} {int((m > 0).sum())} px")

    page.goto(URL); settle(page); upload(page, 0, jpg)
    check("rejects JPEG", page.locator("text=/not allowed|not supported|TIFF or PNG|files are allowed/i").count() > 0 or "Segment tumour" not in body(page))
    page.goto(URL); settle(page); upload(page, 0, gray)
    check("rejects grayscale PNG", "Could not process the input" in body(page))

    page.goto(URL); settle(page)
    page.get_by_text("Use a bundled test-patient slice").click(); settle(page)
    page.get_by_role("button", name="Segment tumour").click(); settle(page)
    check("bundled slice with annotation", "Dice vs annotation" in body(page))
    shot(page, "03_sample_slice_result.png")

    page.goto(URL); settle(page)
    page.get_by_text("NIfTI volumes", exact=True).click(); settle(page)
    for i, m_ in enumerate(("T1", "FLAIR", "T1ce")):
        upload(page, i, mods[m_])
    page.get_by_role("button", name="Segment tumour").click(); settle(page)
    check("2D-model volume inference", "Predicted tumour (FLAIR abnormality) volume" in body(page))
    out = nib.load(download(page, "Download mask (NIfTI)"))
    check("2D-model NIfTI mask geometry", out.shape == data.shape[:3] and np.allclose(out.affine, im.affine), str(out.shape))

    page.goto(URL); settle(page)
    page.get_by_text("3D multimodal (FLAIR, T1, T1ce, T2)", exact=False).click(); settle(page)
    for i, m_ in enumerate(("FLAIR", "T1", "T1ce", "T2")):
        upload(page, i, mods[m_])
    page.get_by_role("button", name="Segment tumour").click(); settle(page)
    # the volume table is drawn on a canvas, so check the result text and download button instead
    check("3D inference WT/TC/ET", "Colour key" in body(page) and "Download segmentation" in body(page))
    shot(page, "04_multimodal_result.png")
    out = nib.load(download(page, "Download segmentation (NIfTI, labels 1/2/4)"))
    lab = np.asanyarray(out.dataobj)
    check("3D mask download", lab.shape == data.shape[:3] and np.allclose(out.affine, im.affine) and set(np.unique(lab)) <= {0, 1, 2, 4},
          f"{lab.shape} labels {np.unique(lab).tolist()}")
    page.get_by_text("Show 3D view").click(); settle(page)
    try:                                              # the chart loads after the page itself reports ready
        page.locator(".js-plotly-plot .gl-container canvas").first.wait_for(timeout=60000)
    except Exception:
        pass
    page.wait_for_timeout(2500)
    check("3D rendering", page.locator(".js-plotly-plot").count() == 1)
    page.locator(".js-plotly-plot").screenshot(path=os.path.join(SHOTS, "05_3d_view.png"))

    page.goto(URL); settle(page)
    page.get_by_text("3D multimodal (FLAIR, T1, T1ce, T2)", exact=False).click(); settle(page)
    upload(page, 0, bad); upload(page, 1, mods["T1"]); upload(page, 2, mods["T1ce"]); upload(page, 3, mods["T2"])
    check("rejects corrupt NIfTI", "Could not process the input" in body(page))
    browser.close()

failed = [r for r in results if not r[1]]
print(f"{len(results) - len(failed)}/{len(results)} checks passed")
with open(os.path.join(ROOT, "evaluation", "app_test_results.csv"), "w") as f:
    f.write("check,passed,detail\n" + "".join(f'"{n}",{ok},"{d}"\n' for n, ok, d in results))
sys.exit(1 if failed else 0)
