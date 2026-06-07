import sqlite3

def check_recent_bets():
    con = sqlite3.connect("polybot.db")
    cur = con.cursor()
    
    # Querying the last 3 bets
    cur.execute("SELECT id, direction, bet_amount, confidence, status, pnl FROM bets ORDER BY id DESC LIMIT 3")
    rows = cur.fetchall()
    
    print(f"{'ID':<4} | {'Dir':<5} | {'Amount':<8} | {'Conf':<6} | {'Status':<8} | {'PnL':<8}")
    print("-" * 55)
    
    for row in rows:
        bet_id, direction, amount, conf, status, pnl = row
        print(f"{bet_id:<4} | {direction:<5} | {amount:<8.2f} | {conf:<6.2f} | {status:<8} | {pnl:<8.2f}")
    
    con.close()

if __name__ == "__main__":
    check_recent_bets()