# Blinded contact review form

The form serves all 220 blinded kinematic cases. The first seven labels supplied in chat are prefilled. Model predictions and the answer key are not served.

## Run on the GPU host

```sh
cd /home/sogang/jaehoon/MARDM/private/contact_review_form
python3 server.py --host 127.0.0.1 --port 8765
```

The server prints a generated username/password at startup. It stores annotations in `server_annotations.json` (ignored by Git) and serves the form only on loopback. Stop it with Ctrl-C.

## Open from your computer

Create an SSH tunnel using your usual university GPU SSH destination:

```sh
ssh -L 8765:127.0.0.1:8765 <gpu-ssh-destination>
```

Then open `http://localhost:8765/` and sign in with the credentials printed by the server. Choices save to the server and browser; **Download labels CSV** exports the current responses.
