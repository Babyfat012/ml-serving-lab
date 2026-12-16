# Reverse tunnel: VM gọi được vLLM trên laptop

## Mục tiêu

`curl` **trên VM** tới `127.0.0.1:9000` là tới vLLM `127.0.0.1:8000` **trên laptop**. Có API key. Key SSH của tunnel **không mở được shell** và không dùng được vào việc gì khác.

## Khái niệm

```mermaid
flowchart LR
    subgraph L["Laptop (sau NAT, không ai gọi vào được)"]
        V["vLLM 127.0.0.1:8000<br/>--api-key"]
        S["ssh -R (systemd tự nối lại)"]
    end
    subgraph VM["VM test-vm"]
        D["sshd :22"]
        P["127.0.0.1:9000"]
        C["Open WebUI / curl / Prometheus"]
    end
    S -->|"1. laptop chủ động kết nối ra<br/>eonsr.ddns.net:1109"| D
    C --> P
    P -.->|"2. đi ngược trong kết nối đó"| V
```

- **Vì sao "reverse":** laptop không có IP công khai và có thể đổi mạng liên tục. Vì vậy VM không gọi vào laptop được. Ngược lại, laptop gọi ra VM được. `ssh -R 127.0.0.1:9000:127.0.0.1:8000` bảo sshd trên VM: "mở cổng 9000 bên mày; ai kết nối vào đó thì chuyển ngược về cổng 8000 bên tao".
- **Chỉ nghe `127.0.0.1` trên VM:** cổng 9000 chỉ các tiến trình trên chính VM gọi được. Mặc định `GatewayPorts no` của sshd đã đảm bảo điều này. `ufw` không cần mở gì thêm.
- **User `tunnel` bị khóa chặt.** Nếu laptop bị mất cắp, key tunnel chỉ làm được đúng một việc: mở cổng 9000 trên VM. Cụ thể:
  - không có shell (`/usr/sbin/nologin`), không có TTY;
  - chỉ được **remote forward** (`-R`), và chỉ tới đúng `127.0.0.1:9000`;
  - không được **local forward** (`-L`). Nếu được, key này có thể dùng VM làm bàn đạp vào mạng nội bộ.
- **API key cho vLLM:** mọi tiến trình trên VM đều gọi được `127.0.0.1:9000`. API key đảm bảo chỉ ai có key mới dùng được model. vLLM chỉ kiểm tra key ở `/v1/...`. `/metrics`, `/health`, `/version`, `/tokenize` không cần key. Prometheus ([Prometheus](prometheus.md)) dùng được điều này, nhưng **Nginx ([Nginx và bench-mode](nginx-bench-mode.md)) không được proxy các đường dẫn đó ra ngoài**.
- **Tự nối lại:** dùng `ssh` thường + `systemd` `Restart=always`, không cần `autossh`. `ServerAliveInterval` phát hiện kết nối chết ở phía laptop. `ClientAliveInterval` (trên VM) dọn phiên cũ, để lần nối lại không bị báo "cổng 9000 đang bận".

## Các bước

### 1. Trên laptop: key riêng cho tunnel + API key

```bash
# Key SSH riêng, không passphrase (systemd chạy không có người gõ)
ssh-keygen -t ed25519 -N "" -C "llm-tunnel" -f ~/.ssh/llm_tunnel_ed25519
cat ~/.ssh/llm_tunnel_ed25519.pub        # copy dòng này cho bước 2

# API key cho vLLM, lưu ngoài repo, chỉ bạn đọc được
mkdir -p ~/.config/llm-serving
echo "VLLM_API_KEY=$(openssl rand -hex 32)" > ~/.config/llm-serving/env
chmod 600 ~/.config/llm-serving/env
```

### 2. Trên VM: user `tunnel` bị giới hạn

```bash
sudo adduser --system --group --shell /usr/sbin/nologin --home /home/tunnel tunnel
sudo install -d -m 700 -o tunnel -g tunnel /home/tunnel/.ssh

# Dán public key của bước 1 vào chỗ <PUBKEY>. "restrict" tắt mọi thứ, "port-forwarding" mở lại riêng forward
echo 'restrict,port-forwarding <PUBKEY>' | sudo tee /home/tunnel/.ssh/authorized_keys
sudo chown tunnel:tunnel /home/tunnel/.ssh/authorized_keys
sudo chmod 600 /home/tunnel/.ssh/authorized_keys

# Giới hạn ở sshd: chỉ -R, chỉ 127.0.0.1:9000, phiên chết thì dọn sau ~45 s
sudo tee /etc/ssh/sshd_config.d/20-tunnel.conf >/dev/null <<'EOF'
Match User tunnel
    AllowTcpForwarding remote
    PermitListen 127.0.0.1:9000
    PermitOpen none
    PermitTTY no
    X11Forwarding no
    AllowAgentForwarding no
    ClientAliveInterval 15
    ClientAliveCountMax 3
EOF
sudo sshd -t && sudo systemctl reload ssh
```

Ghi chú:
- `adduser --system` tạo user không mật khẩu. Kết hợp với `PasswordAuthentication no` ở [bảo mật VM](vm-security.md), user này chỉ vào được bằng key.
- Tên file `20-` đọc sau `10-hardening.conf`. Khối `Match` phải nằm cuối, vì mọi dòng sau `Match` đều thuộc về nó. File riêng là cách an toàn nhất.

### 3. Trên laptop: chạy vLLM với API key

```bash
cd ~/eonsr/llm-serving
set -a; source ~/.config/llm-serving/env; set +a     # nạp VLLM_API_KEY vào shell
uv run vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000
```

vLLM tự đọc biến `VLLM_API_KEY`, không cần `--api-key`, để key không lộ trong `ps`. `bench.py` cũng tự đọc biến này. Ở terminal nào chạy `bench.py` thì `source` file env ở terminal đó.

### 4. Thử tunnel bằng tay trước

```bash
ssh -NT -o ExitOnForwardFailure=yes -o IdentitiesOnly=yes -i ~/.ssh/llm_tunnel_ed25519 \
    -R 127.0.0.1:9000:127.0.0.1:8000 -p 1109 tunnel@eonsr.ddns.net
```

Lệnh này **đứng im**. Đó là đúng: tunnel đang mở. Để nguyên, sang VM làm phần **Kiểm tra**. Xong thì `Ctrl+C`.

### 5. Trên laptop: systemd tự giữ tunnel

```bash
mkdir -p ~/.config/systemd/user
cat > ~/.config/systemd/user/llm-tunnel.service <<'EOF'
[Unit]
Description=Reverse tunnel: test-vm 127.0.0.1:9000 -> laptop vLLM 127.0.0.1:8000
After=network-online.target

[Service]
ExecStart=/usr/bin/ssh -NT \
    -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
    -o IdentitiesOnly=yes -o BatchMode=yes -i %h/.ssh/llm_tunnel_ed25519 \
    -R 127.0.0.1:9000:127.0.0.1:8000 -p 1109 tunnel@eonsr.ddns.net
Restart=always
RestartSec=5

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now llm-tunnel
systemctl --user status llm-tunnel --no-pager
```

- `BatchMode=yes`: không bao giờ dừng lại hỏi gì. Thiếu key thì báo lỗi và systemd thử lại sau 5 s.
- Tunnel chạy kể cả khi vLLM đang tắt. Lúc đó gọi `:9000` trên VM sẽ nhận lỗi kết nối, tức là "offline", đúng như [thiết kế](design.md): laptop tắt thì hỏi đáp tạm nghỉ.
- Muốn tunnel chạy cả khi bạn chưa đăng nhập vào laptop: `loginctl enable-linger $USER`.

## Kiểm tra

Trên **VM** (copy API key từ `~/.config/llm-serving/env` trên laptop):

```bash
KEY=<API key>
curl -s 127.0.0.1:9000/v1/models -H "Authorization: Bearer $KEY" | head -c 200   # ✅ thấy Qwen/Qwen2.5-0.5B-Instruct
curl -s -o /dev/null -w "%{http_code}\n" 127.0.0.1:9000/v1/models                # ✅ 401 (không có key)
curl -s 127.0.0.1:9000/version                                                   # ✅ {"version":"0.35.0"} (không cần key)
sudo ss -tlnp | grep 9000                                                        # ✅ chỉ 127.0.0.1:9000
```

Trên **laptop**, key tunnel không làm được gì khác:

```bash
T="-o IdentitiesOnly=yes -i $HOME/.ssh/llm_tunnel_ed25519 -p 1109 tunnel@eonsr.ddns.net"
ssh $T                                              # ✅ PTY allocation request failed / không có shell
ssh $T 'id'                                         # ✅ This account is currently not available
ssh -NT $T -R 127.0.0.1:9001:127.0.0.1:8000 -o ExitOnForwardFailure=yes   # ✅ remote port forwarding failed (sai cổng)
ssh -NT $T -L 8888:192.168.2.1:80 &  sleep 2; curl -s -m 3 localhost:8888; kill %1   # ✅ không lấy được gì (administratively prohibited)
```

Tự nối lại:

```bash
systemctl --user kill llm-tunnel        # giết tiến trình ssh
sleep 8; systemctl --user status llm-tunnel --no-pager | head -5    # ✅ active (running), PID mới
```

Đạt khi: `curl` trên VM gọi được vLLM bằng key, không có key thì nhận 401; key tunnel không mở được shell, không forward được cổng khác; giết tunnel thì nó tự sống lại.

## Kết quả (2026-12-14)

- VM gọi `127.0.0.1:9000/v1/models` có key → thấy `Qwen/Qwen2.5-0.5B-Instruct`; không key → **401**.
- Trên VM chỉ có `127.0.0.1:9000` (sshd), không lộ ra ngoài.
- Key tunnel: không mở được shell (`PTY allocation request failed`), không chạy được lệnh (`This account is currently not available`), không forward được cổng khác (`remote port forwarding failed for listen port 9001`), không local-forward được vào mạng nội bộ (`administratively prohibited`).
- Giết tiến trình tunnel → systemd dựng lại sau khoảng 5 s với PID mới.
- API key ở `~/.config/llm-serving/env` (quyền 600, ngoài repo); service ở `~/.config/systemd/user/llm-tunnel.service`.
