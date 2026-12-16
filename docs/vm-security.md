# Bảo mật VM

## Mục tiêu

VM nằm trên internet (qua port forward) và sẽ đứng trước GPU của laptop. Trước khi cài bất cứ thứ gì lên đó, khóa các cửa cơ bản:

| Lớp | Làm gì | Chặn được gì |
|---|---|---|
| Tài khoản | User riêng có sudo, **tắt đăng nhập root** | Bot dò mật khẩu root, tài khoản dùng chung |
| SSH | **Chỉ cho đăng nhập bằng key**, tắt mật khẩu | Dò mật khẩu (brute force) |
| Tường lửa | `ufw`: chặn mọi cổng vào, chỉ mở SSH | Dịch vụ lỡ nghe `0.0.0.0` bị lộ ra ngoài |
| fail2ban | IP sai nhiều lần thì bị chặn một thời gian | Bot dò liên tục, rác log |
| Cập nhật | `unattended-upgrades` tự cài bản vá bảo mật | Lỗ hổng đã có bản vá mà chưa cài |

Các phase sau sẽ mở thêm cổng 80/443 (bước mở công khai). Open WebUI, đầu tunnel và Prometheus **chỉ nghe `127.0.0.1`**, nên không cần mở cổng cho chúng.

## Chuẩn bị

Điền vào trước khi làm. Các lệnh bên dưới dùng đúng tên biến này:

```bash
VM=eonsr.ddns.net      # hoặc 192.168.2.29 nếu đang ở trong LAN
PORT=1109              # cổng SSH từ ngoài vào (trong LAN thì là 22)
ME=phattl              # user cá nhân sẽ dùng trên VM
```

> **Quy tắc chống tự khóa mình:** từ bước 3 trở đi, **luôn giữ một phiên SSH đang mở** trong một terminal riêng. Mọi thay đổi SSH đều thử bằng **terminal mới**. Nếu terminal mới không vào được thì sửa lại bằng phiên cũ. Nếu lỡ bị khóa hẳn thì vào qua console của hypervisor (nhờ quản trị viên).

## Các bước

### 0. Vào VM, xem hệ điều hành

```bash
ssh -i ~/.ssh/ews_ed25519 -p $PORT root@$VM     # cách đang vào hiện tại (VM: test-vm, Ubuntu 24.04)
sudo apt update && sudo apt upgrade -y
```

### 1. User cá nhân có sudo (bỏ qua nếu đã có)

```bash
sudo adduser $ME
sudo usermod -aG sudo $ME
```

### 2. Đăng nhập bằng key

Trên **laptop**:

```bash
# Đẩy key cá nhân (id_ed25519.pub) vào user mới, đi qua phiên root đang có.
# Không dùng ssh-copy-id vì lệnh đó cần đăng nhập $ME bằng mật khẩu.
# Ghi thẳng tên user và cổng, không dùng biến: biến rỗng thì lệnh hỏng mà khó nhận ra.
cat ~/.ssh/id_ed25519.pub | ssh -i ~/.ssh/ews_ed25519 -p 1109 root@eonsr.ddns.net \
  "install -d -m 700 -o phattl -g phattl /home/phattl/.ssh &&
   cat >> /home/phattl/.ssh/authorized_keys &&
   chown phattl:phattl /home/phattl/.ssh/authorized_keys && chmod 600 /home/phattl/.ssh/authorized_keys"

# Phải vào được mà KHÔNG hỏi mật khẩu. Nếu nó hỏi mật khẩu → key chưa vào, đừng sang bước 3.
ssh -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -o PasswordAuthentication=no -p 1109 phattl@eonsr.ddns.net
sudo -v                                     # sudo hỏi mật khẩu của $ME (đặt ở bước 1) → phải qua được
```

Thêm vào `~/.ssh/config` trên laptop để gõ ngắn `ssh llm-vm`:

```
Host llm-vm
    HostName eonsr.ddns.net
    Port 1109
    User phattl
    IdentityFile ~/.ssh/id_ed25519
```

### 3. Tắt mật khẩu và root

> **Trước khi làm bước này:** key `ews_ed25519` có vẻ là key do quản trị viên cấp để vào `root`. Bước này **chặn mọi đăng nhập root**, kể cả của quản trị viên hoặc script tự động của họ. Báo quản trị viên trước. Nếu họ cần giữ root thì đổi dòng đầu thành `PermitRootLogin prohibit-password` (root vẫn vào được bằng key, nhưng không bằng mật khẩu).

Trên **VM**, đang đăng nhập bằng `$ME` (không phải root), và **giữ phiên này mở**:

```bash
sudo tee /etc/ssh/sshd_config.d/10-hardening.conf >/dev/null <<'EOF'
PermitRootLogin no
PasswordAuthentication no
KbdInteractiveAuthentication no
PubkeyAuthentication yes
EOF
sudo sshd -t && sudo systemctl reload ssh
```

- Tên file bắt đầu bằng `10-` có lý do: sshd lấy **giá trị đầu tiên** nó đọc được cho mỗi tùy chọn, và đọc các file trong `sshd_config.d/` theo thứ tự tên. Ubuntu cài từ cloud image thường có sẵn `50-cloud-init.conf` với `PasswordAuthentication yes`. File `10-` đọc trước nên thắng.
- `sshd -t` kiểm tra cú pháp. Nếu báo lỗi thì **đừng reload**.
- Kiểm tra cấu hình thật đang chạy: `sudo sshd -T | grep -E "permitrootlogin|passwordauthentication"` phải ra `no`.

**Mở terminal mới trên laptop** và thử `ssh llm-vm`. Phải vào được rồi mới làm tiếp.

### 4. Tường lửa `ufw`

```bash
sudo apt install -y ufw
sudo ufw default deny incoming
sudo ufw default allow outgoing
sudo ufw allow OpenSSH     # cổng 22 bên trong VM; router chuyển 1109 → 22
sudo ufw enable
sudo ufw status verbose
```

> **Bẫy Docker (quan trọng cho [Open WebUI](open-webui.md)):** Docker tự ghi luật iptables và **đi vòng qua ufw**. `docker run -p 8080:8080` sẽ mở cổng ra ngoài **dù ufw chặn**. Vì vậy ở [Open WebUI](open-webui.md) luôn viết `-p 127.0.0.1:8080:8080`.

### 5. fail2ban

```bash
sudo apt install -y fail2ban python3-systemd
sudo tee /etc/fail2ban/jail.local >/dev/null <<'EOF'
[sshd]
journalmatch = _SYSTEMD_UNIT=ssh.service + _COMM=sshd
enabled  = true
backend  = systemd
maxretry = 5
findtime = 10m
bantime  = 1h
EOF
sudo systemctl enable --now fail2ban
sleep 3   # chờ fail2ban tạo socket, gọi ngay sẽ báo "Is fail2ban running?"
sudo fail2ban-client status sshd   # "Journal matches" phải là ssh.service
```

> **Bẫy Ubuntu 24.04:** bộ lọc `sshd` mặc định của fail2ban đọc log của unit `sshd.service`, nhưng Ubuntu đặt tên unit là `ssh.service`. Không có dòng `journalmatch` ở trên thì fail2ban chạy mà **không thấy gì**: `Total failed` luôn bằng 0. Thử bằng cách đăng nhập với user không tồn tại, rồi xem `sudo tail /var/log/fail2ban.log` có dòng `Found` hoặc `Ignore ... by ip`.

> **Kiểm tra trước khi tin fail2ban:** VM nằm sau NAT. Đăng nhập từ **mạng ngoài** (ví dụ điện thoại phát 4G), rồi chạy `who` hoặc `sudo journalctl -u ssh -n 5` trên VM.
> - Nếu thấy **IP thật** của mạng 4G: tốt, fail2ban chặn đúng người.
> - Nếu thấy **IP của router** (`192.168.2.x`): router đang NAT cả nguồn. Khi đó fail2ban sẽ chặn **chính router**, tức chặn **mọi người**, kể cả bạn. Trường hợp này phải thêm `ignoreip = 127.0.0.1/8 192.168.2.0/24` vào `[sshd]`. fail2ban gần như mất tác dụng, nhưng tắt mật khẩu ở bước 3 đã chặn được dò mật khẩu rồi.

### 6. Tự cập nhật bản vá bảo mật

```bash
sudo apt install -y unattended-upgrades
sudo dpkg-reconfigure -plow unattended-upgrades     # chọn Yes
systemctl is-active unattended-upgrades
```

Mặc định chỉ cài bản vá **security**, không tự reboot. Khi `/var/run/reboot-required` xuất hiện thì tự chọn lúc reboot.

## Kiểm tra

Từ **laptop**:

```bash
ssh llm-vm 'echo ok'                                          # ✅ in "ok"
ssh -i ~/.ssh/ews_ed25519 -p 1109 root@eonsr.ddns.net        # ✅ Permission denied (publickey)
ssh -o PubkeyAuthentication=no -p 1109 phattl@eonsr.ddns.net  # ✅ Permission denied, KHÔNG hỏi mật khẩu
```

Trên **VM**:

```bash
sudo ufw status verbose          # Default: deny (incoming); chỉ có OpenSSH ALLOW
sudo fail2ban-client status sshd # Currently banned: ... (thường đã có vài IP bot sau vài giờ)
systemctl is-active unattended-upgrades
sudo ss -tlnp                    # chỉ có :22, ngoài ra chỉ còn 127.0.0.x
```

Đạt khi: vào bằng `$ME` + key được; root bị từ chối; mật khẩu bị từ chối; ufw chỉ mở SSH; `ss -tlnp` không có cổng lạ nào nghe `0.0.0.0`.

## Kết quả (2026-12-14)

- VM `test-vm`, Ubuntu 24.04.5, IP LAN 192.168.2.29, SSH từ ngoài `eonsr.ddns.net:1109`. Alias trên laptop: `ssh llm-vm` (nếu đã thêm vào `~/.ssh/config`).
- User `phattl` có sudo, đăng nhập bằng key `id_ed25519`. Mật khẩu bị tắt (`passwordauthentication no`).
- Root: `PermitRootLogin prohibit-password`. Root vẫn vào được bằng key `ews_ed25519` của quản trị viên, không vào được bằng mật khẩu. Đổi sang `no` nếu quản trị viên đồng ý.
- `ufw`: deny incoming, chỉ mở 22/tcp. `unattended-upgrades`: active.
- fail2ban jail `sshd`, `ignoreip = 10.36.36.0/24`. Phải thêm `journalmatch = _SYSTEMD_UNIT=ssh.service ...`; nếu không, fail2ban đọc sai unit và không thấy gì.
- **Có sẵn trên VM từ trước:**
  - `prometheus` (:9090) và `prometheus-node-exporter` (:9100) nghe `*`. Giờ đã bị ufw chặn từ ngoài; sau 15 phút chưa thấy ai gọi vào bị chặn.
  - `enodia` giữ địa chỉ `10.36.36.108` (mạng overlay kiểu VPN). SSH đi vào qua mạng này nên VM thấy nguồn là `10.36.36.x` (`.4`, `.10`). Hệ quả: fail2ban gần như không có tác dụng với các kết nối đi qua đường này; lớp bảo vệ chính là "chỉ đăng nhập bằng key".
- **Bài học:** biến shell rỗng (`$ME`) làm lệnh đẩy key ở bước 2 hỏng âm thầm; đăng nhập rơi về mật khẩu nên không ai nhận ra, đến bước 3 mới lộ. Đã sửa doc: ghi thẳng giá trị và thêm `-o PasswordAuthentication=no` khi thử đăng nhập.
