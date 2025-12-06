import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import hough_line, hough_line_peaks

# QUESTION 1 — LOAD, BINARIZE AND CLEAN THE IMAGE

img_path = "2a.jpg"
img = cv2.imread(img_path)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Binarization (we invert so that the drawing becomes white and the background black)
_, bin_img = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

# Small morphological cleaning
kernel_clean = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
clean = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, kernel_clean)

plt.figure(figsize=(6,5))
plt.title("1. Binary and Cleaned Image")
plt.imshow(clean, cmap="gray")
plt.axis("off")
plt.show()

h, w = clean.shape


# QUESTION 2 — DETECT THE AXES USING HOUGH TRANSFORM

# ROI for horizontal line (X-axis)
roi_x = clean.copy()
roi_x[: int(h * 0.40), :] = 0
roi_x[int(h * 0.90):, :] = 0
kernel_x = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
roi_x = cv2.morphologyEx(roi_x, cv2.MORPH_OPEN, kernel_x)

# ROI for vertical line (Y-axis)
roi_y = clean.copy()
roi_y[:, int(w * 0.40):] = 0
kernel_y = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 50))
roi_y = cv2.morphologyEx(roi_y, cv2.MORPH_OPEN, kernel_y)

# Probabilistic Hough Transform
linesX = cv2.HoughLinesP(
    roi_x, 1, np.pi/180, threshold=50,
    minLineLength=int(w*0.3), maxLineGap=50
)

linesY = cv2.HoughLinesP(
    roi_y, 1, np.pi/180, threshold=50,
    minLineLength=int(h*0.3), maxLineGap=50
)

# Select the largest detected line in each ROI
result = cv2.cvtColor(clean, cv2.COLOR_GRAY2RGB)
best_x = None
best_y = None

if linesX is not None:
    best_x = max(linesX, key=lambda l: np.hypot(l[0][2]-l[0][0], l[0][3]-l[0][1]))[0]
    cv2.line(result, (best_x[0], best_x[1]), (best_x[2], best_x[3]), (0, 200, 255), 5)

if linesY is not None:
    best_y = max(linesY, key=lambda l: np.hypot(l[0][2]-l[0][0], l[0][3]-l[0][1]))[0]
    cv2.line(result, (best_y[0], best_y[1]), (best_y[2], best_y[3]), (255, 140, 0), 5)

plt.figure(figsize=(6,5))
plt.title("2. Axes Detected (Hough Transform)")
plt.imshow(result)
plt.axis("off")
plt.show()


# QUESTION 3 — REMOVE THE CARTESIAN AXES FROM THE IMAGE

def remove_line_roi(img_bin, line, thickness=20):
    x1, y1, x2, y2 = line
    mask = np.zeros_like(img_bin, dtype=np.uint8)

    # Determine if the line is horizontal or vertical
    is_horizontal = abs(y2 - y1) < abs(x2 - x1)

    if is_horizontal:
        y_mid = int((y1 + y2) / 2)
        mask[max(0, y_mid - thickness):min(img_bin.shape[0], y_mid + thickness), :] = 255
    else:
        x_mid = int((x1 + x2) / 2)
        mask[:, max(0, x_mid - thickness):min(img_bin.shape[1], x_mid + thickness)] = 255

    out = img_bin.copy()
    out[mask == 255] = 0
    return out


bin_no_axes = clean.copy()

if best_x is not None:
    bin_no_axes = remove_line_roi(bin_no_axes, best_x, thickness=15)

if best_y is not None:
    bin_no_axes = remove_line_roi(bin_no_axes, best_y, thickness=15)

plt.figure(figsize=(6,5))
plt.title("3. Binary Image Without Axes — Only the Parabola")
plt.imshow(bin_no_axes, cmap="gray")
plt.axis("off")
plt.show()

# QUESTION 4 — EXTRACT REMAINING POINTS AND ROTATE

# Extract coordinates of white pixels (x, y)
ys, xs = np.where(bin_no_axes > 0)
points = np.column_stack((xs, ys))

# Convert a line to coefficients A, B, C (Ax + By + C = 0)
def line_to_ABC(line):
    x1, y1, x2, y2 = line
    A = y2 - y1
    B = -(x2 - x1)
    C = x2*y1 - y2*x1
    return A, B, C

origin = np.array([0, 0])
theta = 0

# Intersection of X-axis and Y-axis (origin of the system)
if best_x is not None and best_y is not None:
    Ax, Bx, Cx = line_to_ABC(best_x)
    Ay, By, Cy = line_to_ABC(best_y)
    D = Ax*By - Ay*Bx

    if D != 0:
        x0 = (Bx*Cy - By*Cx) / D
        y0 = (Cx*Ay - Cy*Ax) / D
        origin = np.array([x0, y0])

        # Angle of the horizontal axis for rotation
        x1, y1, x2, y2 = best_x
        theta = np.arctan2(y2 - y1, x2 - x1)
        theta = -theta  # adjust rotation direction

# Rotate points
cos_t = np.cos(theta)
sin_t = np.sin(theta)

rotated_points = []
for (x, y) in points:
    xt = x - origin[0]
    yt = y - origin[1]
    xr = xt*cos_t + yt*sin_t
    yr = -xt*sin_t + yt*cos_t
    rotated_points.append([xr, yr])

rotated_points = np.array(rotated_points)


# QUESTION 5 — PARABOLA FITTING (LEAST SQUARES + RANSAC)

def fit_parabola_ransac(points, iterations=2000, threshold=10.0):
    best_inliers_count = 0
    best_coeffs = None
    best_mask = None

    X = points[:, 0]
    Y = points[:, 1]
    n = points.shape[0]

    for _ in range(iterations):
        idx = np.random.choice(n, 3, replace=False)

        try:
            coeffs = np.polyfit(X[idx], Y[idx], 2)
        except:
            continue

        p = np.poly1d(coeffs)
        errors = np.abs(Y - p(X))

        mask = errors < threshold
        count = np.sum(mask)

        if count > best_inliers_count:
            best_inliers_count = count
            best_mask = mask
            best_coeffs = np.polyfit(X[mask], Y[mask], 2)

    return best_coeffs, best_mask


coeffs, inliers_mask = fit_parabola_ransac(rotated_points)
a, b, c = coeffs

print(f"Estimated equation: y = {a:.5f}x² + {b:.5f}x + {c:.5f}")

# Plot similar to Figure 2e
x_plot = np.linspace(rotated_points[:,0].min(), rotated_points[:,0].max(), 500)
y_plot = a*x_plot**2 + b*x_plot + c

plt.figure(figsize=(8,6))
plt.title("5. RANSAC Fit — Parabola Found")
plt.scatter(rotated_points[~inliers_mask, 0], rotated_points[~inliers_mask, 1], c='red', s=5, label='Outliers')
plt.scatter(rotated_points[inliers_mask, 0], rotated_points[inliers_mask, 1], c='green', s=5, label='Inliers')
plt.plot(x_plot, y_plot, 'b-', linewidth=2)
plt.gca().invert_yaxis()
plt.legend()
plt.show()

plt.figure(figsize=(8, 6))
plt.title("6. Final Beautified Plot")

# Draw perfect Cartesian axes
plt.axhline(0, color='black', linewidth=1.5)
plt.axvline(0, color='black', linewidth=1.5)

# --- AUXILIARY VARIABLES ---
# Extract X coordinates from rotated points to define the domain
x_rot = rotated_points[:, 0]

# Generate a smooth curve (with 10% margin on each side)
x_range = x_rot.max() - x_rot.min()
x_smooth = np.linspace(x_rot.min() - 0.1 * x_range,
                       x_rot.max() + 0.1 * x_range,
                       500)

# Note: negative sign is used to match the visual orientation of the rotated system
y_smooth = -(a * x_smooth**2 + b * x_smooth + c)

# Plot the curve
# We display -a, -b, -c in the legend to match the inverted curve shown
plt.plot(x_smooth, y_smooth, 'b-', linewidth=2,
         label=f'y = {-a:.4f}x² + {-b:.4f}x + {-c:.1f}')

plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

plt.show()

