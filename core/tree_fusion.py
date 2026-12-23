"""Kết hợp viền mịn của BiRefNet với vùng "cây" do Mask2Former (ADE20K) nhận biết.

BiRefNet chọn cây chính nhưng có thể mất gốc, tán hoặc lấy nhầm vật nổi bật khác.
Mask2Former biết đâu là cây nhưng gộp cả cây phía sau. Hàm fuse lấy phần đúng của mỗi bên.
Khi BiRefNet chọn nhầm vật hoặc cắt dở cây, fuse che phần không phải cây và gọi nó lần hai.
Các ngưỡng được chỉnh bằng mắt trên 610 ảnh của bộ dữ liệu.
"""
import cv2
import numpy as np

SKY = 2
TREE = (4, 72)              # tree, palm
PLANT = 17                  # cây ăn quả tán thấp hay bị nhận là "plant"
# Các lớp chắc chắn không phải cây. Lớp lạ khác (rock, sculpture, column...) được giữ lại
# nếu BiRefNet đã chọn, vì thân bao báp hay bị gán vào đó.
BACKGROUND = (
    0, 1, SKY, 25, 48,                                      # tường, nhà
    3, 6, 9, 11, 13, 16, 29, 46, 52, 53, 54, 68, 91, 94,    # mặt đất, đường, đồi
    21, 26, 60, 61, 128, 140,                               # nước, cầu
    12, 126, 20, 76, 80, 83, 102, 116, 127,                 # người, thú, xe
    32, 38, 43, 51, 69, 86, 87, 93, 100, 115, 123, 125, 138, 149,  # rào, biển, ghế, chậu
)
MAX_SIDE = 1024


def _disk(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


def _grow(mask, radius):
    return cv2.dilate(mask.astype(np.uint8), _disk(radius)) > 0


def _largest(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax() if count > 1 else mask


def _touching(mask, seed):
    """Các vùng liên thông của mask có chạm seed."""
    _, labels = cv2.connectedComponents(mask.astype(np.uint8))
    kept = np.unique(labels[seed & mask])
    return np.isin(labels, kept[kept > 0])


def _runs(row):
    edges = np.flatnonzero(np.diff(np.r_[0, row.astype(np.int8), 0]))
    return list(zip(edges[::2], edges[1::2]))


def _narrow_runs(mask, top, limit):
    out = np.zeros_like(mask)
    for y in range(top, len(mask)):
        for left, right in _runs(mask[y]):
            if right - left <= limit:
                out[y, left:right] = True
    return out


def _trunk(mask, limit, margin, target=None):
    """Đi từ gốc lên theo đoạn hẹp; dừng khi nằm gọn trong target, hoặc ở tán nếu không có target."""
    out, previous = np.zeros_like(mask), None
    for y in range(len(mask) - 1, -1, -1):
        runs = _runs(mask[y])
        if previous is None:
            runs = [run for run in runs if run[1] - run[0] <= limit]
            if not runs:
                continue
            left, right = max(runs, key=lambda run: run[1] - run[0])
        else:
            runs = [run for run in runs
                    if run[0] < previous[1] + margin and run[1] > previous[0] - margin]
            if not runs:
                return out, y
            left, right = min(runs, key=lambda run: abs(sum(run) - sum(previous)))
            if right - left > limit:
                if target is None:
                    return out, y
                # Bụi cây dính vào thân: chỉ giữ cột của thân.
                left, right = max(left, previous[0] - 1), min(right, previous[1] + 1)
        out[y, left:right] = True
        previous = left, right
        if target is not None and target[y, left:right].mean() > .9:
            return out, y
    return out, -1


def _not_sky(rgb, sky, sigma):
    """0 ở điểm trùng màu trời xung quanh, 1 ở lá và cành."""
    known = (sky > .9).astype(np.float32)
    weight = cv2.GaussianBlur(known, (0, 0), sigma)
    color = cv2.GaussianBlur(rgb * known[..., None], (0, 0), sigma)
    distance = np.linalg.norm(rgb - color / np.maximum(weight, 1e-4)[..., None], axis=2)
    return np.where(weight > .01, np.clip((distance - 30) / 40, 0, 1), 1)


def _is_wood(rgb, mask):
    """Vùng chỉ có gỗ: màu xám nâu nhạt, gần như không có lá xanh."""
    if not mask.any():
        return False
    lab = cv2.cvtColor(rgb / 255, cv2.COLOR_RGB2LAB)[mask]
    return np.hypot(lab[:, 1], lab[:, 2]).mean() < 20 and (lab[:, 1] < -4).mean() < .4


def _blur(alpha):
    """Tỉ lệ pixel lưng chừng: cao khi cành rất mảnh hoặc khi model lưỡng lự giữa tán lá."""
    return ((alpha > .1) & (alpha < .9)).sum() / max(1, (alpha > .5).sum())


def _inside_frame(rgb):
    """False ở viền đen thêm vào để đủ khung vuông."""
    visible = rgb.max(axis=2) > 16
    rows, columns = visible.mean(1) > .02, visible.mean(0) > .02
    if not rows.any() or not columns.any():
        return np.ones(visible.shape, bool)
    frame = np.zeros(visible.shape, bool)
    ys, xs = np.flatnonzero(rows), np.flatnonzero(columns)
    frame[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1] = True
    return frame


def _fuse(alpha, probabilities, rgb, segment):
    h, w = alpha.shape

    def px(value):  # Các bán kính được chỉnh trên ảnh 512 pixel.
        return max(1, round(value * max(h, w) / 512))

    def resized(plane):
        return cv2.resize(plane.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    frame = _inside_frame(rgb)
    tree = resized(probabilities[list(TREE)].sum(0)) * frame
    plant = resized(probabilities[PLANT]) * frame
    salient = alpha > .5
    scope = salient if salient.mean() > .02 else frame
    if plant[scope].sum() > tree[scope].sum():
        tree = tree + plant
    plausible = np.maximum(tree + plant, 1 - resized(probabilities[list(BACKGROUND)].sum(0)))
    sky = resized(probabilities[SKY])
    not_sky = _not_sky(rgb, sky, px(25))
    is_tree = tree > .5
    if is_tree.mean() < .003:
        return alpha  # Không nhận ra cây (ví dụ ảnh cận cảnh): giữ kết quả BiRefNet.

    # Cành trụi lá thường nằm trong vùng "sky" nhưng khác màu trời.
    branch = (sky > .4) & (not_sky > .5)
    keep = _grow(is_tree, px(7)) | (plausible > .5) | branch

    def clean(alpha):
        """Bỏ người, thú, nhà, mặt đất; cho biết phần còn lại có phải cây chính không."""
        salient = alpha > .5
        fine = np.where(keep, alpha, 0)
        if (salient & ~keep).sum() > .2 * max(1, salient.sum()):
            fine = np.minimum(fine, np.maximum(np.clip((plausible - .3) / .4, 0, 1), branch))
        core = fine > .5
        if (core & is_tree).sum() < .003 * h * w:
            return fine, core, False
        core = _largest(core)
        bottom = np.where(core)[0].max()
        return fine, core, (
            _touching(is_tree, core)[bottom + 1:].sum() <= .3 * core.sum()
            and (core & is_tree).sum() >= .1 * core.sum())

    def look_again():
        """Che phần không phải cây rồi tách lại, để vật khác không lấn át cây."""
        scene = _largest(is_tree | (salient & (plausible > .5)))
        scene = cv2.GaussianBlur(_grow(scene, px(6)).astype(np.float32), (0, 0), px(2))[..., None]
        return segment((rgb * scene + 235 * (1 - scene)).astype(np.uint8))

    fine, core, reliable = clean(alpha)
    second, expected = None, _largest(is_tree).sum()
    clouds = cv2.morphologyEx((core & (sky > .4)).astype(np.uint8), cv2.MORPH_OPEN, _disk(px(5)))
    blur = _blur(alpha)
    if (not reliable or core.sum() < .1 * expected          # vật khác hoặc chỉ một mẩu cây
            or (salient & ~keep).sum() > .3 * salient.sum()   # lẫn nhiều nền
            or clouds.sum() > .1 * core.sum()
            or (blur > .4 and not _is_wood(rgb, core))):      # cây bị cắt dở
        second = look_again()
        fine2, core2, reliable2 = clean(second)
        unfinished = blur > .4 and reliable and core.sum() >= .1 * expected
        if unfinished:
            # Phần thêm phải nối vào đúng chỗ lượt đầu còn lưỡng lự, nếu không nó là cây nền.
            soft = (alpha > .08) & (alpha < .92)
            new = (second > .5) & ~_grow(salient, px(4))
            new = cv2.morphologyEx(new.astype(np.uint8), cv2.MORPH_OPEN, _disk(px(4)))
            unfinished = ((soft & _grow(new, px(6))).sum() < .1 * soft.sum()
                          or _blur(second) > .4 * blur)
        if reliable2 and core2.sum() > .3 * expected and not unfinished and _blur(second) < 1:
            alpha, fine, core, reliable = second, fine2, core2, True
        elif core.sum() < .1 * expected and not _is_wood(rgb, core):
            reliable = False

    if reliable:
        connected = _touching(is_tree, core)
        ys, xs = np.where(core)
        top, bottom, width = ys.min(), ys.max(), np.ptp(xs) + 1
        # Từ gốc lên tới chỗ tán xòe ra, không nhận thêm bụi cây hai bên thân.
        canopy_end = bottom + 1
        while canopy_end > top:
            columns = np.flatnonzero(core[canopy_end - 1])
            if len(columns) and np.ptp(columns) + 1 >= .4 * width:
                break
            canopy_end -= 1
        hull = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.column_stack((xs, ys)).astype(np.int32)), 1)
        zone = _grow(hull, px(12))
        reach = round(.5 * (bottom - top))
        zone[:int(ys.mean()), max(0, xs.min() - reach):xs.max() + reach + 1] = True
        zone[canopy_end:] = False
        missing = connected & (zone | _grow(core, px(5)))
        # Chỉ bù mảng thật sự thiếu; khe trời giữa cành đã được BiRefNet xử lý.
        handled = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE, _disk(px(8))) > 0
        solid = cv2.morphologyEx((missing & ~handled).astype(np.uint8), cv2.MORPH_OPEN, _disk(px(4)))
        compact = core.sum() > .6 * hull.sum()
        bare = _is_wood(rgb, core)
        soft = (alpha > .08) & (alpha < .92)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(solid)
        wanted = np.zeros((h, w), bool)
        for index in range(1, count):
            part = labels == index
            rise = (top - stats[index, cv2.CC_STAT_TOP]) / (bottom - top + 1)
            if stats[index, cv2.CC_STAT_AREA] < .03 * core.sum():
                wanted |= part & (not compact and not bare)
                continue
            if bare and rise > .1:
                wanted |= part  # BiRefNet chỉ lấy thân và cành: tán nằm phía trên.
                continue
            # Mép sắc: BiRefNet đã cắt đúng cây, phần ngoài là nền. Mép nhòe: cây bị cắt dở.
            contact = soft[_grow(part, px(14)) & _grow(core, px(12)) & connected]
            edge = contact.mean() if contact.size else 0
            if alpha is second:
                wanted |= part & (edge > .6)
                continue
            if compact and (edge < .3 or rise < 0):
                continue
            if second is None:
                second = look_again()
            if (second > .5)[part].mean() > .5:
                wanted |= part & (second > .5)
        solid = wanted
        missing &= _grow(solid, px(5))

        lower = _touching(tree > .35, core)
        lower[:max(0, bottom - round(.25 * (bottom - top)))] = False
        below = connected.copy()
        if bottom - canopy_end > .08 * (bottom - top):
            # Đã thấy thân: chỉ nối dài đúng cột thân, không đi sang bụi cây bên cạnh.
            columns = np.flatnonzero(core[max(0, bottom - px(6)):].any(0))
            side = px(4)
            outside = np.ones(w, bool)
            outside[max(0, columns[0] - side):columns[-1] + side + 1] = False
            lower[:, outside] = below[:, outside] = False
        for _ in range(6):  # Bỏ qua cọc hoặc cây nhỏ không nối tới cây chính.
            path, _ = _trunk(lower, .25 * width, px(4), core)
            if not path.any():
                break
            if (path & core).any():
                missing |= path
                break
            lower &= ~path
        missing |= _narrow_runs(below, max(0, bottom - px(4)), .25 * width)
        missing = _touching(missing | core, core) & (is_tree | missing)
        near = _grow(core | missing, px(8))
        fine = np.where(near | _touching(fine > .3, near), fine, 0)
    else:
        # BiRefNet chọn sai đối tượng: dùng vùng cây lớn nhất.
        missing = _largest(is_tree)
        width = np.ptp(np.where(missing)[1]) + 1
        path, y = _trunk(missing, .4 * width, px(4))
        # Đường dò có thể lọt qua khe tán; chỉ cắt khi phần bị bỏ là bụi thấp.
        if (missing[y + 1:] & ~path[y + 1:]).sum() < .25 * missing.sum():
            missing[y + 1:] = path[y + 1:]
        fine = np.zeros_like(alpha)

    added = np.clip((tree - .25) / .4, 0, 1) * _grow(missing, 1)
    # Mảng sáng và phẳng là trời hoặc tường bị gộp vào tán.
    gray = rgb.mean(axis=2)
    size = 2 * px(3) + 1
    mean = cv2.blur(gray, (size, size))
    deviation = np.sqrt(np.maximum(cv2.blur(gray * gray, (size, size)) - mean * mean, 0))
    added *= not_sky * ~((mean > 110) & (deviation < 8))
    return np.maximum(fine, added)


def fuse(alpha, probabilities, rgb, segment):
    """alpha HxW trong [0, 1]; probabilities 150xhxw của ADE20K; rgb HxWx3. Trả alpha mới.

    segment(rgb uint8) -> alpha: chạy lại BiRefNet khi lượt đầu chọn sai hoặc thiếu."""
    alpha = alpha.astype(np.float32)
    h, w = alpha.shape
    scale = min(1, MAX_SIDE / max(h, w))
    if scale == 1:
        return _fuse(alpha, probabilities, rgb.astype(np.float32), segment).astype(np.float32)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    small_rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    # Chỉ phóng phần thay đổi để giữ viền gốc của BiRefNet trên ảnh lớn.
    change = (_fuse(small, probabilities, small_rgb, segment) - small).astype(np.float32)
    return np.clip(alpha + cv2.resize(change, (w, h), interpolation=cv2.INTER_LINEAR), 0, 1)
