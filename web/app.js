const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

let trajectory = [];

let mapInfo = null;
let trackImage = null;

async function loadMap()
{
    mapInfo = await fetch("/web/map_info.json").then(r => r.json());
    trackImage = new Image();
    trackImage.src = mapInfo.image;
    await trackImage.decode();
}

function worldToScreen(x, y)
{
    const px = (x - mapInfo.origin_x) / mapInfo.resolution;
    const py = trackImage.height - ((y - mapInfo.origin_y) / mapInfo.resolution);

    return {
        x: px * canvas.width / trackImage.width,
        y: py * canvas.height / trackImage.height
    };
}

async function loop()
{
    try
    {
        const data = await fetch("/live_state.json?" + Date.now()).then(r => r.json());
        document.getElementById("step").innerText = data.step;
        document.getElementById("reward").innerText = data.reward.toFixed(2);

        if (data.x !== undefined && data.y !== undefined)
        {
            trajectory.push({
                x: data.x,
                y: data.y
            });
        }

        ctx.clearRect(0,0,canvas.width,canvas.height);
        ctx.drawImage(trackImage,0,0,canvas.width,canvas.height);

        if (trajectory.length > 1)
        {
            ctx.strokeStyle = "red";
            ctx.lineWidth = 2;
            ctx.beginPath();
            const first = worldToScreen(trajectory[0].x,trajectory[0].y);
            ctx.moveTo(first.x,first.y);

            for (const point of trajectory)
            {
                const p =worldToScreen(point.x,point.y);
                ctx.lineTo(p.x,p.y);
            }

            ctx.stroke();
        }

        if (trajectory.length > 0)
        {
            const current =
                worldToScreen(
                    trajectory[trajectory.length - 1].x,
                    trajectory[trajectory.length - 1].y
                );

            ctx.fillStyle = "lime";
            ctx.beginPath();
            ctx.arc(current.x,current.y,8,0,Math.PI * 2);
            ctx.fill();
        }
    }
    catch(e)
    {
        console.error(e);
    }

    setTimeout(loop,50);
}

(async () =>
{
    await loadMap();

    loop();
})();