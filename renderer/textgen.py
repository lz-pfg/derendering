"""Random sign strings: real sign phrases, numbers/prices/times, and random alphanumerics (no language prior)."""

CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ .-:/'"
PHRASES = ['EXIT', 'SLOW', 'STOP', 'OPEN', 'CLOSED', 'MPH', 'ROAD WORK', 'LEFT LANE', 'RIGHT LANE', 'DETOUR',
           'DOWNTOWN', 'AIRPORT', 'EXPRESS', 'LOCAL', 'NEXT STOP', 'GATE', 'PLATFORM', 'TRACK', 'DELAYED',
           'ON TIME', 'BOARDING', 'CANCELLED', 'ARRIVAL', 'DEPARTURE', 'PARKING', 'FULL', 'SPACES', 'REGULAR',
           'DIESEL', 'PREMIUM', 'UNLEADED', 'CASH', 'CREDIT', 'SPEED LIMIT', 'MERGE', 'ACCIDENT AHEAD',
           'LANES CLOSED', 'USE CAUTION', 'BRIDGE', 'TUNNEL', 'NORTH', 'SOUTH', 'EAST', 'WEST', 'CENTER',
           'MAIN ST', 'PARK AVE', 'TRANSIT', 'WELCOME', 'SALE', 'PHARMACY', 'HOTEL', 'BANK', 'TIME', 'TEMP']


def random_text(rng, max_len=12):
    r = rng.random()
    if r < 0.35:
        t = str(rng.choice(PHRASES))
        if rng.random() < 0.4:
            t = t + ' ' + str(rng.integers(1, 99))
    elif r < 0.55:
        k = rng.integers(0, 4)
        t = [f"{rng.integers(1, 9)}.{rng.integers(0, 99):02d}", f"{rng.integers(5, 8)}5 MPH",
             f"{rng.integers(0, 23):02d}:{rng.integers(0, 59):02d}", str(rng.integers(1, 9999))][k]
    else:
        L = int(rng.integers(3, max_len + 1))
        al = CHARSET[:36]
        t = ''.join(rng.choice(list(al), size=L))
        if L > 5 and rng.random() < 0.3:
            i = int(rng.integers(2, L - 2))
            t = t[:i] + ' ' + t[i + 1:]
    return t[:max_len].strip() or 'A'
