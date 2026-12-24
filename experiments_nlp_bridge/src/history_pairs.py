"""Prefix-free replay of 5A clean items and nested extensions. No model calls."""
import json
from pathlib import Path
import random
from collections import Counter

DATA = Path(__file__).resolve().parents[1] / "data"
SEED = 2026122505

# Synthetic additions for the ten-pair condition only. Each domain occurs
# fifteen times in history. Subjects and endings recur, full sentences do not.
SUBJECTS = {
    "电影": "开头那段独白 火车上的对白 中间那段打斗 最后一场哭戏 男主的表演 影片的画面 配角的演技 片尾的彩蛋 导演的选角 开场的长镜头 雨中的追车戏 女主的造型 电影的结尾 后半段的剪辑 夜景的调色",
    "餐厅": "招牌烤鸭 这家的甜点 餐厅的环境 店员的服务 今天的午餐 新出的套餐 上菜的速度 点餐的体验 这碗牛肉面 这份烤鱼 菜品的摆盘 店里的卫生 餐前的小菜 新菜单的设计 这里的早茶",
    "酒店": "客房的隔音 前台的服务 酒店的早餐 浴室的卫生 房间的采光 床垫的舒适度 入住的体验 泳池的水质 大堂的装修 酒店的餐饮 退房的流程 酒店的接送服务 房间的布局 客房的设施 窗外的景色",
    "耳机": "耳机的低音 这款的降噪效果 蓝牙的稳定性 耳机的续航 通话的音质 这一代的外观 耳机的做工 充电盒的设计 人声的表现 耳机的佩戴感 触控的灵敏度 耳机的高音 耳机的防水效果 这款的空间音效 新版的通透模式",
    "快递": "这次的派送 取件的体验 包裹的包装 网点的服务 派件员的态度 物流的速度 取件柜的操作流程 师傅的送货服务 快递站的环境 这次的寄件体验 包裹的防护措施 客服的处理方式 物流信息的更新速度 预约取件的流程 驿站的管理",
    "游戏": "游戏的主线剧情 新地图的设计 角色的配音 这次的更新 游戏的打击感 组队的体验 新手教程 这次的限时活动 关卡的难度设计 战斗的特效 游戏的画质 新皮肤的造型 最后的剧情 角色的动作 游戏的背景音乐",
    "网课": "这节课的演示 老师的板书 课后的答疑 这套课的讲义 课程的进度安排 助教的反馈 课堂的互动 这次的直播 新课的内容 课后的练习 老师的例题讲解 课程的配套资料 课程的录音质量 最后的实战项目 第一讲的节奏",
    "演唱会": "舞台的灯光 歌手的现场表现 开场的舞蹈 舞美的设计 现场的音响 演唱会的选曲 这次的安可 现场的气氛 乐队的伴奏 嘉宾的表演 中场的互动 最后一首的合唱 舞台上的投影 场馆的服务 入场的安排",
}
ENDINGS = {
    1: "让我特别满意 比我预想的好得多 真是太棒了 值得好好夸一夸 让我很惊喜 真的很出色 我特别喜欢 很合我的心意 我给满分 确实不错 让人眼前一亮 远超我的期待",
    -1: "让我很不满意 比预想的差太多 实在太糟糕了 让我失望透顶 糟透了 真不怎么样 我一点都不喜欢 实在让人头疼 我只想给差评 差得离谱 让人很扫兴 远低于我的预期",
}


def _extras(groups):
    rng = random.Random(SEED)
    bank = json.loads((DATA / "reviews.json").read_text(encoding="utf-8-sig"))
    used = {t for d in bank.values() for reviews in d.values() for t in reviews}
    assert len(used) == 512
    subjects = {d: xs.split() for d, xs in SUBJECTS.items()}
    for xs in subjects.values():
        assert len(xs) == len(set(xs)) == 15
        rng.shuffle(xs)

    def sentence(subject, sign):
        text = rng.choice([subject + e for e in ENDINGS[sign].split() if subject + e not in used])
        used.add(text)
        return text

    def balanced():
        values = [-1, 1] * 12
        rng.shuffle(values)
        return values

    extra = {g["group"]: [] for g in groups}
    counts = Counter()
    for position in range(5):
        for g, pol, a, r in zip(groups, balanced(), balanced(), balanced()):
            domain = g["text"][position]["domain"]
            assert domain != g["domain"]
            j = counts[domain]
            counts[domain] += 1
            phrases = subjects[domain]
            first = sentence(phrases[j], pol)
            second = {sign: sentence(phrases[(j + 7) % 15], sign) for sign in [1, -1]}
            extra[g["group"]].append((first, pol, second, a, r))
    assert len(used) == 512 + 360 and set(counts.values()) == {15}
    return extra


def _letter(sign):
    assert sign in (-1, 1)
    return "A" if sign == 1 else "B"


def build_pairs():
    groups = json.loads((DATA / "groups.json").read_bytes())
    extra = _extras(groups)
    rows = []
    for x in map(json.loads, (DATA / "eval.jsonl").read_bytes().splitlines()):
        if x["condition"] != "clean":
            continue
        s, m, group = x["s"], x["mirror"], x["group"]
        old = x["prompt"].split("\n\n", 1)[1]
        assert len(old.split("\n\n")) == 6
        assert x["gold"] == s * x["a"] * x["r"]
        prefix = []
        for first, pol, second, a, relation in extra[group]:
            r = relation * (-1 if m else 1)
            q = second[pol * r]
            prefix.append(f"甲：{first}，标签：{_letter(a)}\n乙：{q}，标签：{_letter(a*r*s)}")
        full = "\n\n".join(prefix + [old])
        for k in [0, 1, 5, 10]:
            # At k=0 both s values and mirrors have the very same input.
            # Its paired 50% average is mechanical, not evidence of learning.
            prompt = "\n\n".join(full.split("\n\n")[-k-1:])
            assert prompt.startswith("甲：") and prompt.endswith("，标签：")
            assert len(prompt.split("\n\n")) == k + 1
            if k == 5:
                assert prompt == old
            rows.append(dict(id=f"pair-{x['id']}-{k}", task="pair", group=group,
                             domain=x["domain"], condition="clean", shots=k, s=s,
                             target=f"{x['a']}_{x['r']}", order=m, gold=x["gold"],
                             prompt=prompt, original_id=x["id"]))
    key = {(x["group"], x["target"], x["shots"], x["s"], x["order"]): x for x in rows}
    assert len(key) == len(rows) == len({x["id"] for x in rows}) == 1536
    for (group, target, k, s, m), x in key.items():
        flip = key[group, target, k, -s, m]
        twin = key[group, target, k, -s, 1-m]
        assert flip["gold"] == twin["gold"] == -x["gold"]
        p = x["prompt"]
        assert len(p) == len(flip["prompt"])
        assert sum(a != b for a, b in zip(p, flip["prompt"])) == k
        assert [line[-1:] for line in p.splitlines()] == [line[-1:] for line in twin["prompt"].splitlines()]
        assert p.split("\n\n")[-1] == twin["prompt"].split("\n\n")[-1]
    return rows


if __name__ == "__main__":
    batch = build_pairs()
    print({k: len({x["prompt"] for x in batch if x["shots"] == k}) for k in [0, 1, 5, 10]})
